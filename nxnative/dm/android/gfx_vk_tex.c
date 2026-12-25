// Android port, Vulkan backend: formats, textures, views, samplers and the texture / sampler ID tables (see gfx_vk.h).
//   A texture object's image is found by its storage: textures over the same pool, offset and description share one image (as nvn_mtl.m's storage-sharing
//   table), which is how a render target and the texture a later pass samples it through meet. A packaged texture (packaged layout, CPU-written) is filled
//   from the guest's block-linear bytes (nvn_deswizzle on the CPU into scratch memory, copied in by the upload command buffer) and filled again when the
//   dirty-page tracker saw a write to its pages; any other texture is the GPU's (render targets, images), filled only by GPU work.
//   Version 1 keeps every image in VK_IMAGE_LAYOUT_GENERAL after its first use, ordered by whole-pipeline barriers.
#include "gfx_vk.h"
#include "movie_zc.h"   // zero-copy movie pictures: textures over a decoder pool's picture slot (zc_tex_wants, zc_tex_refresh)
#include "nvn_tex.h"
#include "../gfx/tex/nvn_deswizzle.h"
#include "nvn_hmap.h"
#include "nvn_queue.h"
#include "gfx_vk_cpu_storage.h"   // storage the GPU writes, uncompressed textures taken from storage (nvn_mtl.m gws_span / cpu_unc)
#include <string.h>
#include <sys/mman.h>
#include "../gfx/tex/nvn_bc.h"

int nvn_dirty_since_span(const void *span, const void *addr, size_t len, uint64_t stamp);
const void *nvn_dirty_span(const void *addr, size_t len);
void nvn_dirty_protect(const void *addr, size_t len); void nvn_dirty_release(const void *addr, size_t len); uint64_t nvn_dirty_released(void); int nvn_dirty_runs(void);
uint64_t nvn_dirty_now(void);

// ---------------- formats ----------------
enum { K_NONE, K_FLOAT, K_INT, K_SINT };
typedef struct { uint16_t vk; uint8_t noalpha, rb, kind; } fent;   // vk: VkFormat (16 bits suffice for the core formats; ASTC / packed extras computed)
#define F(v) {v, 0, 0, K_FLOAT}
#define FX(v) {v, 1, 0, K_FLOAT}
#define U(v) {v, 0, 0, K_INT}
#define UX(v) {v, 1, 0, K_INT}
#define I(v) {v, 0, 0, K_SINT}
#define IX(v) {v, 1, 0, K_SINT}
static const fent FT[0x9D] = {
    [0x01] = F(VK_FORMAT_R8_UNORM), F(VK_FORMAT_R8_SNORM), U(VK_FORMAT_R8_UINT), I(VK_FORMAT_R8_SINT),
    [0x05] = F(VK_FORMAT_R16_SFLOAT), F(VK_FORMAT_R16_UNORM), F(VK_FORMAT_R16_SNORM), U(VK_FORMAT_R16_UINT), I(VK_FORMAT_R16_SINT),
    [0x0A] = F(VK_FORMAT_R32_SFLOAT), U(VK_FORMAT_R32_UINT), I(VK_FORMAT_R32_SINT),
    [0x0D] = F(VK_FORMAT_R8G8_UNORM), F(VK_FORMAT_R8G8_SNORM), U(VK_FORMAT_R8G8_UINT), I(VK_FORMAT_R8G8_SINT),
    [0x11] = F(VK_FORMAT_R16G16_SFLOAT), F(VK_FORMAT_R16G16_UNORM), F(VK_FORMAT_R16G16_SNORM), U(VK_FORMAT_R16G16_UINT), I(VK_FORMAT_R16G16_SINT),
    [0x16] = F(VK_FORMAT_R32G32_SFLOAT), U(VK_FORMAT_R32G32_UINT), I(VK_FORMAT_R32G32_SINT),
    // 0x19-0x24 three-component formats: not sampleable on mobile GPUs (vertex input only, see vk_vertex_format)
    [0x25] = F(VK_FORMAT_R8G8B8A8_UNORM), F(VK_FORMAT_R8G8B8A8_SNORM), U(VK_FORMAT_R8G8B8A8_UINT), I(VK_FORMAT_R8G8B8A8_SINT),
    [0x29] = F(VK_FORMAT_R16G16B16A16_SFLOAT), F(VK_FORMAT_R16G16B16A16_UNORM), F(VK_FORMAT_R16G16B16A16_SNORM), U(VK_FORMAT_R16G16B16A16_UINT), I(VK_FORMAT_R16G16B16A16_SINT),
    [0x2E] = F(VK_FORMAT_R32G32B32A32_SFLOAT), U(VK_FORMAT_R32G32B32A32_UINT), I(VK_FORMAT_R32G32B32A32_SINT),
    [0x31] = U(VK_FORMAT_S8_UINT), F(VK_FORMAT_D16_UNORM), F(VK_FORMAT_X8_D24_UNORM_PACK32), F(VK_FORMAT_D32_SFLOAT), F(VK_FORMAT_D24_UNORM_S8_UINT), F(VK_FORMAT_D32_SFLOAT_S8_UINT),
    [0x37] = FX(VK_FORMAT_R8G8B8A8_SRGB), F(VK_FORMAT_R8G8B8A8_SRGB),
    // NVN packed names run from low bits to high bits; Vulkan PACK16 names
    // run from high bits to low bits. RGB565 has R in bits 0..4, B in 11..15.
    [0x39] = F(VK_FORMAT_A4B4G4R4_UNORM_PACK16), FX(VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR), F(VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR), F(VK_FORMAT_B5G6R5_UNORM_PACK16),
    [0x3D] = F(VK_FORMAT_A2B10G10R10_UNORM_PACK32), U(VK_FORMAT_A2B10G10R10_UINT_PACK32), F(VK_FORMAT_B10G11R11_UFLOAT_PACK32), F(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32),
    [0x41] = F(VK_FORMAT_BC1_RGB_UNORM_BLOCK), F(VK_FORMAT_BC1_RGBA_UNORM_BLOCK), F(VK_FORMAT_BC2_UNORM_BLOCK), F(VK_FORMAT_BC3_UNORM_BLOCK),
             F(VK_FORMAT_BC1_RGB_SRGB_BLOCK), F(VK_FORMAT_BC1_RGBA_SRGB_BLOCK), F(VK_FORMAT_BC2_SRGB_BLOCK), F(VK_FORMAT_BC3_SRGB_BLOCK),
    [0x49] = F(VK_FORMAT_BC4_UNORM_BLOCK), F(VK_FORMAT_BC4_SNORM_BLOCK), F(VK_FORMAT_BC5_UNORM_BLOCK), F(VK_FORMAT_BC5_SNORM_BLOCK),
             F(VK_FORMAT_BC7_UNORM_BLOCK), F(VK_FORMAT_BC7_SRGB_BLOCK), F(VK_FORMAT_BC6H_SFLOAT_BLOCK), F(VK_FORMAT_BC6H_UFLOAT_BLOCK),
    // *_UI2F / *_I2F: integer storage read as float without normalization = Vulkan's scaled formats
    [0x51] = F(VK_FORMAT_R8_USCALED), F(VK_FORMAT_R8_SSCALED), F(VK_FORMAT_R16_USCALED), F(VK_FORMAT_R16_SSCALED), U(VK_FORMAT_R32_UINT), I(VK_FORMAT_R32_SINT),
    [0x57] = F(VK_FORMAT_R8G8_USCALED), F(VK_FORMAT_R8G8_SSCALED), F(VK_FORMAT_R16G16_USCALED), F(VK_FORMAT_R16G16_SSCALED), U(VK_FORMAT_R32G32_UINT), I(VK_FORMAT_R32G32_SINT),
    [0x63] = F(VK_FORMAT_R8G8B8A8_USCALED), F(VK_FORMAT_R8G8B8A8_SSCALED), F(VK_FORMAT_R16G16B16A16_USCALED), F(VK_FORMAT_R16G16B16A16_SSCALED), U(VK_FORMAT_R32G32B32A32_UINT), I(VK_FORMAT_R32G32B32A32_SINT),
    [0x69] = F(VK_FORMAT_A2B10G10R10_SNORM_PACK32), I(VK_FORMAT_A2B10G10R10_SINT_PACK32), F(VK_FORMAT_A2B10G10R10_USCALED_PACK32), F(VK_FORMAT_A2B10G10R10_SSCALED_PACK32),
    [0x6D] = FX(VK_FORMAT_R8G8B8A8_UNORM), FX(VK_FORMAT_R8G8B8A8_SNORM), UX(VK_FORMAT_R8G8B8A8_UINT), IX(VK_FORMAT_R8G8B8A8_SINT),
    [0x71] = FX(VK_FORMAT_R16G16B16A16_SFLOAT), FX(VK_FORMAT_R16G16B16A16_UNORM), FX(VK_FORMAT_R16G16B16A16_SNORM), UX(VK_FORMAT_R16G16B16A16_UINT), IX(VK_FORMAT_R16G16B16A16_SINT),
    [0x76] = FX(VK_FORMAT_R32G32B32A32_SFLOAT), UX(VK_FORMAT_R32G32B32A32_UINT), IX(VK_FORMAT_R32G32B32A32_SINT),
    [0x95] = F(VK_FORMAT_R5G6B5_UNORM_PACK16), FX(VK_FORMAT_A1R5G5B5_UNORM_PACK16), F(VK_FORMAT_A1R5G5B5_UNORM_PACK16), F(VK_FORMAT_R5G5B5A1_UNORM_PACK16),
    [0x99] = FX(VK_FORMAT_B8G8R8A8_UNORM), F(VK_FORMAT_B8G8R8A8_UNORM), FX(VK_FORMAT_B8G8R8A8_SRGB), F(VK_FORMAT_B8G8R8A8_SRGB),
};
static vkfmt_t g_fmt[0x9D]; static uint8_t g_fmt_done[0x9D];
// BC decoded on the CPU: what each BC format decodes into (dec 1 BC1 RGB, 2 BC1, 3 BC2, 4 BC3, 5 / 6 BC4 unsigned / signed, 7 / 8 BC5, 9 / 10 BC6H unsigned / signed, 11 BC7)
static void bc_target(vkfmt_t *o) {
    int srgb = o->vk == VK_FORMAT_BC1_RGB_SRGB_BLOCK || o->vk == VK_FORMAT_BC1_RGBA_SRGB_BLOCK || o->vk == VK_FORMAT_BC2_SRGB_BLOCK || o->vk == VK_FORMAT_BC3_SRGB_BLOCK || o->vk == VK_FORMAT_BC7_SRGB_BLOCK;
    VkFormat rgba = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    switch (o->vk) {
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK: o->dec = 1; o->vk = rgba; o->dbpp = 4; break;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: o->dec = 2; o->vk = rgba; o->dbpp = 4; break;
    case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK: o->dec = 3; o->vk = rgba; o->dbpp = 4; break;
    case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK: o->dec = 4; o->vk = rgba; o->dbpp = 4; break;
    case VK_FORMAT_BC4_UNORM_BLOCK: o->dec = 5; o->vk = VK_FORMAT_R8_UNORM; o->dbpp = 1; break;
    case VK_FORMAT_BC4_SNORM_BLOCK: o->dec = 6; o->vk = VK_FORMAT_R8_SNORM; o->dbpp = 1; break;
    case VK_FORMAT_BC5_UNORM_BLOCK: o->dec = 7; o->vk = VK_FORMAT_R8G8_UNORM; o->dbpp = 2; break;
    case VK_FORMAT_BC5_SNORM_BLOCK: o->dec = 8; o->vk = VK_FORMAT_R8G8_SNORM; o->dbpp = 2; break;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: o->dec = 9; o->vk = VK_FORMAT_R16G16B16A16_SFLOAT; o->dbpp = 8; break;
    case VK_FORMAT_BC6H_SFLOAT_BLOCK: o->dec = 10; o->vk = VK_FORMAT_R16G16B16A16_SFLOAT; o->dbpp = 8; break;
    default: o->dec = 11; o->vk = rgba; o->dbpp = 4; break;   // BC7
    }
}
// Decodes BC blocks (rows of whole blocks pitch bytes apart, (h + 3) / 4 rows a slice, z slices) into w x h x z texels of f->vk, rows of w * f->dbpp bytes
static void bc_decode(const vkfmt_t *f, const uint8_t *src, size_t pitch, uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) {
    // Retain the renderer's tight-output interface; the shared decoder also
    // accepts explicit row/slice pitches and buffer bounds for copy paths.
    static const uint8_t formats[] = {0, 0x41, 0x42, 0x43, 0x44, 0x49, 0x4a, 0x4b, 0x4c, 0x50, 0x4f, 0x4d};
    if (!w || !h || !z || !f->dbpp || h > UINT32_MAX - 3 || f->dec >= sizeof formats || !formats[f->dec])
        die("[vk] invalid CPU BC decode dimensions or format");
    size_t rows = (h + 3) / 4;
    if (pitch > SIZE_MAX / rows || pitch * rows > SIZE_MAX / z ||
        (size_t)w > SIZE_MAX / f->dbpp || (size_t)w * f->dbpp > SIZE_MAX / h ||
        (size_t)w * f->dbpp * h > SIZE_MAX / z) die("[vk] CPU BC decode size overflow");
    size_t row = (size_t)w * f->dbpp, slice = pitch * rows;
    if (nvn_bc_decode(formats[f->dec], w, h, z, src, slice * z, pitch, slice,
                      dst, row * h * z, row, row * h)) die("[vk] invalid CPU BC decode layout");
}
void vk_bc_decode(const vkfmt_t *f, const uint8_t *src, size_t pitch, uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) { bc_decode(f, src, pitch, w, h, z, dst); }
static pthread_mutex_t g_fmt_mu = PTHREAD_MUTEX_INITIALIZER;
const vkfmt_t *vk_fmt(int f) {
    if (f <= 0 || f >= 0x9D) return NULL;
    if (__atomic_load_n(&g_fmt_done[f], __ATOMIC_ACQUIRE)) return g_fmt[f].kind ? &g_fmt[f] : NULL;   // made already: no lock (the replay looks formats up for every texture it binds)
    pthread_mutex_lock(&g_fmt_mu);
    if (!g_fmt_done[f]) {
        vkfmt_t *o = &g_fmt[f]; memset(o, 0, sizeof *o);
        fent e = FT[f];
        if (f >= 0x79 && f <= 0x94) { int k = (f - 0x79) % 14; e = (fent){(uint16_t)(VK_FORMAT_ASTC_4x4_UNORM_BLOCK + 2 * k + (f >= 0x87)), 0, 0, K_FLOAT}; }
        if (e.vk) {
            int bw, bh; o->bpb = (uint8_t)nvn_fmt_bpb(f, &bw, &bh); o->bw = (uint8_t)bw; o->bh = (uint8_t)bh;
            o->vk = (VkFormat)(e.vk == (uint16_t)VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR ? VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR : e.vk);
            if (f == 0x33) {   // DEPTH24: X8_D24 where the device renders to it, else D32
                VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_X8_D24_UNORM_PACK32, &fp);
                if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) o->vk = VK_FORMAT_D32_SFLOAT;
            }
            if (f == 0x31) {   // STENCIL8 alone: a combined format where the device has no S8 attachments
                VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_S8_UINT, &fp);
                if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) o->vk = VK_FORMAT_D24_UNORM_S8_UINT;
            }
            o->depth = f >= 0x32 && f <= 0x36; o->stencil = f == 0x31 || f == 0x35 || f == 0x36 || (f == 0x31);
            o->compressed = o->bw > 1 || o->bh > 1;
            o->is_int = e.kind == K_INT || e.kind == K_SINT; o->is_sint = e.kind == K_SINT; o->kind = 1;
            o->swz = (VkComponentMapping){VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, e.noalpha ? VK_COMPONENT_SWIZZLE_ONE : VK_COMPONENT_SWIZZLE_IDENTITY};
            if (o->compressed && o->vk >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && o->vk <= VK_FORMAT_BC7_SRGB_BLOCK && !V.has_bc) {
                // no BC on the device (the Adreno 618 / 619 drivers of 2021, 512.530): an uncompressed image the CPU decodes into (bc_decode), 4 to 8 times the memory
                VkFormat bc = o->vk; bc_target(o); o->compressed = 0;
                VKLOG("texture format %#x (VkFormat %d): the device has no BC textures, decoded on the CPU into VkFormat %d", f, bc, o->vk);
            }
            if (o->vk >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && o->vk <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK && !V.has_astc) {
                o->kind = 0;   // said once per format: these textures went missing with nothing in the log
                VKLOG("[RED] texture format %#x (VkFormat %d) needs ASTC (textureCompressionASTC_LDR), which the device lacks: textures in it are not drawn", f, o->vk);
            }
        }
        __atomic_store_n(&g_fmt_done[f], 1, __ATOMIC_RELEASE);   // published once complete
    }
    pthread_mutex_unlock(&g_fmt_mu);
    return g_fmt[f].kind ? &g_fmt[f] : NULL;
}
static VkImageAspectFlags aspect_of(const vkfmt_t *f) {
    if (f->vk == VK_FORMAT_S8_UINT) return VK_IMAGE_ASPECT_STENCIL_BIT;
    if (f->depth || f->stencil) return VK_IMAGE_ASPECT_DEPTH_BIT | (f->vk == VK_FORMAT_D24_UNORM_S8_UINT || f->vk == VK_FORMAT_D32_SFLOAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

// ---------------- images ----------------
static unsigned layers_of(const nvn_texdesc *d) { return d->target == 4 || d->target == 9 ? (d->depth ? d->depth : 1) : d->target == 8 ? 6 : d->target == 3 ? (d->height ? d->height : 1) : 1; }
static VkImageViewType vtype_of(int target) {
    switch (target) {
    case 0: return VK_IMAGE_VIEW_TYPE_1D; case 3: return VK_IMAGE_VIEW_TYPE_1D_ARRAY; case 2: return VK_IMAGE_VIEW_TYPE_3D;
    case 4: case 6: return VK_IMAGE_VIEW_TYPE_2D_ARRAY; case 8: return VK_IMAGE_VIEW_TYPE_CUBE; case 9: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}
// storage key: textures with the same pool, offset and description share one image
typedef struct { uint64_t pool; int64_t off; nvn_texdesc d; } akey;
static nvn_hmap g_by_key = {.klen = sizeof(akey)};     // akey → vkimg_t*
static nvn_hmap g_by_serial = {.klen = sizeof(uint64_t)};  // serial → vkimg_t* (images with no storage key: no pool memory)
static pthread_mutex_t g_img_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_rmu;   // (defined with the registry below; declared here for the lock profile)
// DM_VK_LOCK_PROF=1 (start-up; off by default): holds and waits of g_img_mu and g_rmu of 1 ms or more, by the line that took the lock, with the threads'
// names: the first 60 as lines, a table every 600 presents (vk_lock_prof_report). Off: one predictable branch a lock
#include <sys/prctl.h>
typedef struct { int line, tid; uint64_t t0; } lp_hold;
static lp_hold g_lp_h[2]; static int g_lp_on = -1;
static struct { int line; uint32_t n_hold, n_wait; uint64_t hold_ns, wait_ns, max_hold; } g_lp_t[2][64];
static uint64_t lp_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static int lp_which(pthread_mutex_t *m) { return m == &g_img_mu ? 0 : m == &g_rmu ? 1 : -1; }
static void lp_add(int w, int line, int hold, uint64_t ns) {
    for (int i = 0; i < 64; i++) if (g_lp_t[w][i].line == line || !g_lp_t[w][i].line) { g_lp_t[w][i].line = line;
        if (hold) { g_lp_t[w][i].n_hold++; g_lp_t[w][i].hold_ns += ns; if (ns > g_lp_t[w][i].max_hold) g_lp_t[w][i].max_hold = ns; } else { g_lp_t[w][i].n_wait++; g_lp_t[w][i].wait_ns += ns; } return; } }
static void lp_lock(pthread_mutex_t *m, int line) {
    int w = g_lp_on ? lp_which(m) : -1;
    if (w < 0) { pthread_mutex_lock(m); return; }
    if (g_lp_on < 0) { const char *e = getenv("DM_VK_LOCK_PROF"); g_lp_on = e && atoi(e) > 0; if (!g_lp_on) { pthread_mutex_lock(m); return; } }
    if (!pthread_mutex_trylock(m)) { g_lp_h[w] = (lp_hold){line, gettid(), lp_now()}; return; }
    uint64_t t0 = lp_now(); int hl = __atomic_load_n(&g_lp_h[w].line, __ATOMIC_RELAXED), ht = __atomic_load_n(&g_lp_h[w].tid, __ATOMIC_RELAXED);
    pthread_mutex_lock(m); uint64_t t1 = lp_now(); g_lp_h[w] = (lp_hold){line, gettid(), t1};
    if (t1 - t0 >= 1000000) { lp_add(w, line, 0, t1 - t0); static int n; if (n++ < 60) { char nm[17] = {0}; prctl(PR_GET_NAME, nm);
        VKLOG("lock profile: %s at line %d waited %.2f ms (%s; held at line %d by tid %d when the wait began)", w ? "g_rmu" : "g_img_mu", line, (t1 - t0) / 1e6, nm, hl, ht); } }
}
static void lp_unlock(pthread_mutex_t *m, int line) {
    int w = g_lp_on > 0 ? lp_which(m) : -1;
    if (w >= 0) { uint64_t d = lp_now() - g_lp_h[w].t0; int hl = g_lp_h[w].line;
        if (d >= 1000000) { lp_add(w, hl, 1, d); static int n; if (n++ < 60) { char nm[17] = {0}; prctl(PR_GET_NAME, nm);
            VKLOG("lock profile: %s held %.2f ms, taken at line %d, released at line %d (%s)", w ? "g_rmu" : "g_img_mu", d / 1e6, hl, line, nm); } } }
    pthread_mutex_unlock(m);
}
void vk_lock_prof_report(void) {
    if (g_lp_on <= 0) return;
    for (int w = 0; w < 2; w++) for (int i = 0; i < 64 && g_lp_t[w][i].line; i++) if (g_lp_t[w][i].n_hold || g_lp_t[w][i].n_wait)
        VKLOG("lock profile (cumulative): %s line %d: %u holds of 1 ms or more (%.1f ms, longest %.2f), %u waits of 1 ms or more (%.1f ms)", w ? "g_rmu" : "g_img_mu", g_lp_t[w][i].line,
              g_lp_t[w][i].n_hold, g_lp_t[w][i].hold_ns / 1e6, g_lp_t[w][i].max_hold / 1e6, g_lp_t[w][i].n_wait, g_lp_t[w][i].wait_ns / 1e6);
}
static pthread_mutex_t g_img_new_mu = PTHREAD_MUTEX_INITIALIZER;   // the makers of images, one at a time (vk_tex_, DM_VK_IMG_UNLOCKED); taken before g_img_mu
static int img_unlocked_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_IMG_UNLOCKED"); v = !(e && *e == '0'); } return v; }
#define pthread_mutex_lock(m) lp_lock((m), __LINE__)
#define pthread_mutex_unlock(m) lp_unlock((m), __LINE__)
static uint64_t g_native_image_generation, g_native_image_pinned_bytes;
static void native_image_changed(vkimg_t *im);
static void native_image_resize(vkimg_t *im, uint64_t bytes);
// The sRGB / UNORM twin of a format (the one reinterpretation games make of uncompressed colour targets), VK_FORMAT_UNDEFINED when it has none
static VkFormat srgb_twin(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB; case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB; case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32: return VK_FORMAT_A8B8G8R8_SRGB_PACK32; case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default: return VK_FORMAT_UNDEFINED;
    }
}
// the uint (sint) format of a texel size, for a storage view that reads or writes the raw bits of a float or unorm texture (gfx_vk_exec.c tex_desc_for). VK_FORMAT_UNDEFINED
// when the size has none, or the device cannot store into that format
VkFormat vk_int_fmt(uint32_t bytes, int sint) {
    VkFormat f;
    switch (bytes) {
    case 1: f = sint ? VK_FORMAT_R8_SINT : VK_FORMAT_R8_UINT; break;
    case 2: f = sint ? VK_FORMAT_R16_SINT : VK_FORMAT_R16_UINT; break;
    case 4: f = sint ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT; break;
    case 8: f = sint ? VK_FORMAT_R32G32_SINT : VK_FORMAT_R32G32_UINT; break;
    case 16: f = sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT; break;
    default: return VK_FORMAT_UNDEFINED;
    }
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, f, &fp);
    return fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT ? f : VK_FORMAT_UNDEFINED;
}
// DM_VK_UBWC (start-up, bits): 1, uncompressed colour images get a format list (their format and its sRGB twin) instead of a free MUTABLE_FORMAT, which Adreno
// needs to keep UBWC framebuffer compression; views in another format then use the image's own (vk_tex_view). 2, depth / stencil images are made without
// MUTABLE_FORMAT and EXTENDED_USAGE (their views always take the image's own format). Unicorn Overlord on an Adreno 730: 1 cut GPU time by 35-40%. Both are the
// default (3): Super Mario Bros. Wonder's world map on the Adreno 830 took 8.7-8.9 ms of GPU a frame instead of 11.8, the same picture (1 alone: 9.5-10.0 ms).
// Xenoblade Chronicles 3's field took 22.9-23.0 ms against 23.0-23.6 (its own shading dominates), with clouds in every frame of a sky turn and no idle flicker;
// Graveyard Keeper 2, Advance Wars and DKCR drew the same pictures. A colour view in another format than the image's and its twin is logged [RED] (vk_tex_view):
// such a game wants DM_VK_UBWC=2 in its profile. 4 (off by default): with 1, colour images flagged as images also list the uint and the sint format of their texel
// size, for storage views that read or write their raw bits (tex_desc_for). A cross-class list may make Adreno / Turnip drop UBWC on those images, which was not
// measured, so only a profile that needs it turns it on (DM_VK_UBWC=7); without it such a view falls back to the image's own format (vk_tex_view_as)
static int ubwc_mode(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_UBWC"); v = e ? atoi(e) : 3; } return v; }
// A float colour format the device cannot store to from a shader (Adreno: E5B9G9R9 and B10G11R11 have no STORAGE_IMAGE feature) is promoted to R16G16B16A16_SFLOAT when the image needs
// numeric image stores through that same format. A different-format storage view can instead write packed bits (for example R32F over RGB9E5).
// Defer the choice until storage preflight knows the effective view; the builder IMAGE flag alone cannot distinguish numeric stores from bit reinterpretation.
static VkFormat storage_promote(const vkfmt_t *f) {
    if (!f || (f->vk != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && f->vk != VK_FORMAT_B10G11R11_UFLOAT_PACK32)) return VK_FORMAT_UNDEFINED;
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, f->vk, &fp); if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) return VK_FORMAT_UNDEFINED;
    vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_R16G16B16A16_SFLOAT, &fp); return fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_UNDEFINED;
}
// Uncompressed colour views of the same texel size are Vulkan-compatible. Decoded/compressed/depth views need separate rules.
static int storage_view_compatible(const vkfmt_t *base, const vkfmt_t *view) {
    return base && view && !base->compressed && !view->compressed && !base->dec && !view->dec &&
        !base->depth && !view->depth && !base->stencil && !view->stencil &&
        base->bw == 1 && base->bh == 1 && view->bw == 1 && view->bh == 1 && base->bpb && base->bpb == view->bpb;
}
static vkimg_t *img_new(const tex_t *t, const vkfmt_t *f, VkImageUsageFlags extra_usage, VkFormat storage_format) {
    vkimg_t *im = calloc(1, sizeof *im);
    if (!im) return NULL;
    native_image_changed(im);
    const nvn_texdesc *d = &t->d;
    int storage_reinterpret = (extra_usage & VK_IMAGE_USAGE_STORAGE_BIT) && storage_format != VK_FORMAT_UNDEFINED && storage_format != f->vk;
    vkfmt_t pf; VkFormat pv = (extra_usage & VK_IMAGE_USAGE_STORAGE_BIT) && !storage_reinterpret ? storage_promote(f) : VK_FORMAT_UNDEFINED;
    if (pv) { pf = *f; pf.vk = pv; pf.swz = (VkComponentMapping){0}; f = &pf; im->promoted = 1; extra_usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        static int nl; if (nl++ < 8) VKLOG("image %ux%ux%u nvn format %#x (vk %d) promoted to R16G16B16A16_SFLOAT for image stores (flags %#x, target %d)", d->width, d->height, d->depth, d->format, pv, d->flags, d->target); }
    im->w = d->width ? d->width : 1; im->h = d->target == 0 || d->target == 3 ? 1 : (d->height ? d->height : 1);
    im->d = d->target == 2 ? (d->depth ? d->depth : 1) : 1; im->layers = layers_of(d);
    im->levels = d->levels ? d->levels : 1; im->samples = d->samples > 1 ? d->samples : 1; im->target = d->target; im->nvn_format = d->format;
    im->fmt = f->vk; im->vtype = vtype_of(d->target); im->aspect = aspect_of(f);
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, f->vk, &fp);
    VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | extra_usage;
    if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if ((d->flags & NVN_TEXTURE_FLAGS_IMAGE) && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) u |= VK_IMAGE_USAGE_STORAGE_BIT;
    // a texture over a movie decoder's picture slot (movie_zc.h): the zero-copy conversion writes it as a storage image (zc_tex_refresh; without the usage it goes through a staging copy)
    if (t->mem && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && zc_tex_wants(t->mem, t->L.size)) u |= VK_IMAGE_USAGE_STORAGE_BIT;
    // a block-compressed texture can be drawn into through a view in the uncompressed format of its block size (Mario Kart 8 Deluxe writes BC3 blocks into its
    // reflection cubemaps through RGBA32UI views): with EXTENDED_USAGE the image may carry a usage its own format lacks, and an attachment view needs it on the image
    if (f->compressed && !f->dec && (f->bpb == 16 || f->bpb == 8)) { VkFormatProperties up; vkGetPhysicalDeviceFormatProperties(V.pd, f->bpb == 16 ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32_UINT, &up);
        if (up.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; }
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL,
        // a square single-sample 2D array with at least six layers too: shaders read one as a cube (Pokémon Legends: Arceus's reflection probes; the view was refused by the validation layer without the flag)
        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | (d->target == 8 || d->target == 9 || (d->target == 4 && im->layers >= 6 && im->w == im->h && im->samples <= 1) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0) |
        (d->target == 2 ? VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT : 0) | (f->compressed ? VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT : 0),
        d->target == 2 ? VK_IMAGE_TYPE_3D : d->target == 0 || d->target == 3 ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D, f->vk,
        {im->w, im->h, im->d}, im->levels, im->layers, (VkSampleCountFlagBits)im->samples, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if (im->samples > 1) ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    VkFormat fl[4] = {f->vk, srgb_twin(f->vk), 0, 0}; uint32_t nfl = fl[1] ? 2 : 1;
    VkImageFormatListCreateInfo fli = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, NULL, nfl, fl};
    if (!storage_reinterpret && !f->compressed && (ubwc_mode() & (im->aspect == VK_IMAGE_ASPECT_COLOR_BIT ? 1 : 2))) {   // (a depth format has no twin: a list of itself, no MUTABLE_FORMAT)
        im->fixed_fmt = 1; im->fmt2 = fl[1]; ci.pNext = &fli;
        // a colour image flagged as an image may be stored into as integers (a shader declares r32ui over an RGBA8 texture, FINAL FANTASY TACTICS' UI composite:
        // tex_desc_for): with DM_VK_UBWC bit 4, its list takes the uint and the sint format of its texel size, which a storage view in them then may use
        if ((ubwc_mode() & 4) && (d->flags & NVN_TEXTURE_FLAGS_IMAGE) && im->aspect == VK_IMAGE_ASPECT_COLOR_BIT) {   // (DM_VK_UBWC bit 4)
            im->fmt_cls[0] = vk_int_fmt(f->bpb, 0); im->fmt_cls[1] = vk_int_fmt(f->bpb, 1);
            if (im->fmt_cls[0]) fl[nfl++] = im->fmt_cls[0];
            if (im->fmt_cls[1]) fl[nfl++] = im->fmt_cls[1];
            fli.viewFormatCount = nfl; }
        ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_EXTENDED_USAGE_BIT; if (nfl == 1) ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    im->usage = ci.usage; im->cflags = ci.flags;
    VkImageCompressionControlEXT icc = {VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT, (void *)ci.pNext, VK_IMAGE_COMPRESSION_DISABLED_EXT, 0, NULL};
    if (V.has_comp_ctl && ci.pNext == &fli && ((ci.usage & VK_IMAGE_USAGE_STORAGE_BIT) || (d->flags & NVN_TEXTURE_FLAGS_IMAGE))) {
        int e5 = 0, r32 = 0; for (uint32_t k = 0; k < nfl; k++) { e5 |= fl[k] == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32; r32 |= fl[k] == VK_FORMAT_R32_UINT; }
        if (e5 && r32) { ci.pNext = &icc; static int once; if (!once) { once = 1; VKLOG("image %ux%u: stored as R32_UINT and sampled as RGB9E5: made uncompressed (VK_EXT_image_compression_control)", im->w, im->h); } }
    }
    VkResult r = vkCreateImage(V.dev, &ci, NULL, &im->img);
    if (r && f->compressed && (ci.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {   // the driver refused the attachment usage on a compressed image: as before, without it
        VKRED_ONCE(96, "compressed image format %#x refused colour-attachment usage (%d): created without it", d->format, r);
        ci.usage &= ~(VkImageUsageFlags)VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; im->usage = ci.usage; r = vkCreateImage(V.dev, &ci, NULL, &im->img); }
    if (r) { VKRED_ONCE(10, "vkCreateImage failed (%d): %ux%ux%u format %#x (vk %d) target %d levels %u layers %u samples %u", r, im->w, im->h, im->d, d->format, f->vk, d->target, im->levels, im->layers, im->samples); free(im); return NULL; }
    VkMemoryRequirements req; vkGetImageMemoryRequirements(V.dev, im->img, &req);
    // Probe (logging only): an image of 256 MB or more, with whether its pool is VIRTUAL (sparse on the Switch, where only its touched pages have memory; here it is made
    // whole). Before a size cap such as droidplay-core 6ab2640b4's: whether any game makes one at all
    if (req.size >= (256ull << 20)) { static int n; if (n++ < 8) VKLOG("[probe] image of %.0f MB: %ux%ux%u, %u levels, %u layers, nvn format %#x (vk %d), texture flags %#x, pool flags %#x%s",
        req.size / 1048576.0, im->w, im->h, im->d, im->levels, im->layers, d->format, f->vk, d->flags, t->pool ? t->pool->flags : 0, t->pool && (t->pool->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) ? " (VIRTUAL: sparse on the Switch)" : ""); }
    if ((ci.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) && im->w >= 256) { static int n; if (n++ < 16)   // UBWC check: a compressed target takes room for its metadata
        VKLOG("target %ux%u format %d%s: %llu bytes", im->w, im->h, f->vk, im->fixed_fmt ? " (format-listed)" : "", (unsigned long long)req.size); }
    VkDeviceSize moff;
    if (!(im->mem = vk_image_memory(&req, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT), &moff, &im->sub))) {
        if (!vk_image_memory_soft_failed()) VKRED_ONCE(11, "image memory allocation failed (%llu bytes)", (unsigned long long)req.size);   // (the prefetch's memory is on its way: it asks again)
        vkDestroyImage(V.dev, im->img, NULL); free(im); return NULL; }
    VKCHK(vkBindImageMemory(V.dev, im->img, im->mem, moff));
    im->layout = VK_IMAGE_LAYOUT_UNDEFINED; im->vkbytes = req.size;
    return im;
}
void vk_tex_prepare(VkCommandBuffer cb, vkimg_t *im) {
    if (im->layout == VK_IMAGE_LAYOUT_GENERAL) return;
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img, {im->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    im->layout = VK_IMAGE_LAYOUT_GENERAL;
    // A new image's contents are undefined in Vulkan, where new Switch memory reads 0 (nxnative's Metal backend zeroes new textures too). Xenoblade Chronicles 3's water keeps
    // a texture that builds on its previous frame: made again by the switch to docked mode, it started from leftover memory, and blocks of it stayed on the water from then on.
    // So an image starts as zeros, before an upload or a draw replaces them. Block-compressed images can't be cleared; they are always uploaded
    const vkfmt_t *f = vk_fmt(im->nvn_format);
    if (!(im->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) || (f && f->compressed)) return;
    VkImageSubresourceRange r = {im->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    if (im->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) { VkClearDepthStencilValue z = {0, 0}; vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &r); }
    else { VkClearColorValue z = {{0, 0, 0, 0}}; vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &r); }
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}
// Upload a packaged texture from guest memory: each level and layer deswizzled into scratch memory, copied in by the upload command buffer.
// A texture of a sparse virtual pool (hle_nvn.c: OCTOPATH TRAVELER streams each texture into a virtual pool of its own and maps its tiles from physical pools) has no memory at its
// address on Android: private memory cannot be aliased on Linux (darwin_compat.c vm_remap), so its bytes are read through the pool's page table (nvn_sparse_copy, unmapped pages as 0)
// and uploaded again when a mapping in its range changes or the CPU writes a physical page behind it (nvn_sparse_since), as the Mac's replay does
int nvn_sparse_pool(const void *pool); uint64_t nvn_sparse_gen(void); uint64_t nvn_sparse_copy(const void *pool, void *dst, uint64_t a, uint64_t n);
int nvn_sparse_since(const void *pool, uint64_t a, uint64_t n, uint64_t gen, uint64_t stamp); void nvn_sparse_protect(const void *pool, uint64_t a, uint64_t n);
static int sparse_tex(const tex_t *t) { return t->pool && nvn_sparse_pool(t->pool); }
uint64_t g_pkg_n, g_pkg_bytes, g_pkg_ns;   // packaged texture uploads: count, bytes, CPU time (the replay's per-frame line)
static void pkg_upload_(vkimg_t *im, const tex_t *t, const vkfmt_t *f);
// Eight interleaved FNV-1a lanes over 8-byte words, folded at the end. One lane made every word wait for the previous multiply: on the Odin 3 the hash
// of a packaged texture took 2.6x as long as deswizzling it (1024x1024 RGBA8 with mips: 0.65 ms against 0.25 ms; 8 lanes: 0.105 ms), and Ocarina of Time hashes
// every idle texture again when a camera turn draws it (about 1,570 textures, 455 MB, entering the world). Only compared with itself (pkg_upload, vk_tex)
static uint64_t pkg_hash(const uint8_t *m, size_t n) {
    uint64_t h[8]; for (int k = 0; k < 8; k++) h[k] = 1469598103934665603ull ^ (uint64_t)k; size_t i = 0;
    for (; i + 64 <= n; i += 64) for (int k = 0; k < 8; k++) { uint64_t w; memcpy(&w, m + i + 8 * k, 8); h[k] = (h[k] ^ w) * 1099511628211ull; }
    uint64_t r = 0; for (int k = 0; k < 8; k++) r = (r ^ h[k]) * 1099511628211ull;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, m + i, 8); r = (r ^ w) * 1099511628211ull; }
    for (; i < n; i++) r = (r ^ m[i]) * 1099511628211ull;
    return r ^ (uint64_t)n;
}
static void pkg_upload(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    pkg_upload_(im, t, f);
    clock_gettime(CLOCK_MONOTONIC, &b); g_pkg_ns += (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec)); g_pkg_n++; g_pkg_bytes += t->L.size;
}
static void pkg_upload_(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {
    { static int n; const char *e = getenv("DM_VK_LOG_UPLOADS"); if (e && atoi(e) && n < 60) { n++;   // which packaged textures are (re-)uploaded
        VKLOG("upload: serial %llu %ux%ux%u nvn format %#x (vk %d) target %d levels %u layers %u flags %#x stride %u size %llu mem %p, tileH*100+pkg_layout %d%s",
              (unsigned long long)t->serial, t->d.width, t->d.height, t->d.depth, t->d.format, f->vk, t->d.target, im->levels, im->layers, t->d.flags, t->d.stride, (unsigned long long)t->L.size,
              (const void *)t->mem, (int)t->L.tileH * 100 + t->d.pkg_layout, im->packaged > 1 ? " (again)" : ""); } }
    if (im->packaged < 100) im->packaged++;
    if (im->promoted) { VKRED_ONCE(171, "a packaged upload of an image promoted for image stores (nvn format %#x, %ux%u): skipped, its texels are not the guest's layout", t->d.format, t->d.width, t->d.height); return; }
    int staged = im->layout != VK_IMAGE_LAYOUT_GENERAL && vk_stage_wanted();   // a first upload with the submission's scratch over its cap: through the bounded staging buffer (gfx_vk_core.c)
    VkCommandBuffer cb = staged ? vk_stage_cmd() : vk_upload_cmd();
    if (im->layout != VK_IMAGE_LAYOUT_GENERAL) vk_tex_prepare(cb, im);
    const uint8_t *mem = t->mem; uint8_t *copy = NULL;
    if ((im->pkg_sparse = sparse_tex(t))) {   // through the page table (see above); its physical pages stay protected, so no sweep releases them (pkg_mem NULL)
        im->pkg_vgen = nvn_sparse_gen(); nvn_sparse_protect(t->pool, (uint64_t)(uintptr_t)t->mem, t->L.size); im->pkg_stamp = nvn_dirty_now(); im->pkg_seen = im->pkg_stamp;
        im->pkg_span = NULL; im->pkg_mem = NULL; im->pkg_len = 0; im->pkg_released = 0;
        if (!(copy = malloc(t->L.size))) return;
        uint64_t miss = nvn_sparse_copy(t->pool, copy, (uint64_t)(uintptr_t)t->mem, t->L.size); mem = copy;
        { static int n; const char *e = getenv("DM_VK_LOG_SPARSE"); if (e && atoi(e) && n < 400) { n++;   // which sparse textures are read, and how much of them was not mapped yet
            VKLOG("sparse upload: serial %llu %ux%ux%u format %#x levels %u flags %#x size %#llx mem %p pool %p tileH %u: %#llx bytes not mapped%s", (unsigned long long)t->serial, t->d.width, t->d.height,
                  t->d.depth, t->d.format, im->levels, t->d.flags, (unsigned long long)t->L.size, (const void *)t->mem, t->pool, t->L.tileH, (unsigned long long)miss, im->packaged > 1 ? " (again)" : ""); } }
    } else {
        nvn_dirty_protect(t->mem, t->L.size);
        im->pkg_stamp = nvn_dirty_now(); im->pkg_span = nvn_dirty_span(t->mem, t->L.size); im->pkg_seen = im->pkg_stamp;
        im->pkg_mem = t->mem; im->pkg_len = t->L.size; im->pkg_released = 0; im->pkg_hash = pkg_hash(t->mem, t->L.size);
    }
    int linear = (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) != 0;
    unsigned bw = f->bw ? f->bw : 1, bh = f->bh ? f->bh : 1, bpb = f->bpb;
    if (!bpb) { free(copy); VKRED_ONCE(12, "packaged texture format %#x has no block size", t->d.format); return; }
    for (unsigned lv = 0; lv < im->levels; lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, z = im->d >> lv ? im->d >> lv : 1;
        uint32_t bx = (w + bw - 1) / bw, by = (h + bh - 1) / bh; size_t pitch = (size_t)bx * bpb, slab = pitch * by * z;
        for (unsigned ly = 0; ly < im->layers; ly++) {
            VkBuffer sb; VkDeviceSize so; uint8_t *blocks = f->dec ? malloc(slab) : NULL, *dst = blocks ? blocks : staged ? vk_stage_alloc(slab, 16, &sb, &so) : vk_scratch(slab, 16, &sb, &so);
            if (f->dec && !blocks) { free(copy); return; }
            if (linear) {   // linear storage: rows of the texture's stride, one level, one layer
                size_t stride = t->d.stride ? t->d.stride : pitch;
                for (uint32_t y = 0; y < by * z; y++) memcpy(dst + y * pitch, mem + (size_t)y * stride, pitch);
            } else if (nvn_deswizzle(&t->d, lv, ly, mem, dst, pitch)) { free(blocks); free(copy); VKRED_ONCE(13, "deswizzle refused texture format %#x target %d", t->d.format, t->d.target); return; }
            if (blocks) { dst = staged ? vk_stage_alloc((size_t)w * h * z * f->dbpp, 16, &sb, &so) : vk_scratch((size_t)w * h * z * f->dbpp, 16, &sb, &so); bc_decode(f, blocks, pitch, w, h, z, dst); free(blocks); }   // (BC the device lacks)
            VkBufferImageCopy r = {so, 0, 0, {im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, lv, ly, 1}, {0, 0, 0}, {w, h, z}};
            vkCmdCopyBufferToImage(cb, sb, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        }
    }
    free(copy);
}
static int packaged_tex(const tex_t *t);
static int cpu_content_tex(const tex_t *t, const vkfmt_t *f);
static int unc_rule(void); static void cpu_unc_dropped(uint64_t serial);
static int lin_copy(vkimg_t *im, const tex_t *t, const vkfmt_t *f); static int linear_storage(const tex_t *t);
static void vk_tex_view_drop_all(vkimg_t *im);
// Images over the same memory with different descriptions (the storage key differs) are separate Vulkan images: on the Switch a texture sees what another
// one over its memory rendered, here it does not. They are linked both ways at creation (up to 8 each), and a sampled image older than an overlapping
// image's last rendering is logged ([alias] stale read), to find what a game reinterprets
static uint64_t g_wseq;
static void alias_link(vkimg_t *im) {
    for (uint32_t i = 0; i < g_by_key.cap; i++) {
        vkimg_t *o = g_by_key.vals[i]; if (!o || o == im || o->pool != im->pool || o->off >= im->off + im->size || im->off >= o->off + o->size) continue;
        if (im->novl < 8 && o->novl < 8) { im->ovl[im->novl++] = o; o->ovl[o->novl++] = im; }
    }
}
static void alias_unlink(vkimg_t *im) {
    for (int i = 0; i < im->novl; i++) { vkimg_t *o = im->ovl[i]; for (int j = 0; j < o->novl; j++) if (o->ovl[j] == im) { o->ovl[j] = o->ovl[--o->novl]; break; } }
    im->novl = 0;
}
static void alias_check(vkimg_t *im) {   // im is about to be sampled
    for (int i = 0; i < im->novl; i++) {
        vkimg_t *o = im->ovl[i]; if (o->wseq <= im->wseq || o->wseq <= im->rseen) continue;
        im->rseen = o->wseq;
        static int n; if (n++ < 200) VKLOG("[alias] stale read: %ux%u fmt %#x levels %u at %+lld..%+lld sampled, but %ux%u fmt %#x levels %u at %+lld..%+lld rendered over its memory later",
            im->w, im->h, im->nvn_format, im->levels, (long long)im->off, (long long)(im->off + im->size), o->w, o->h, o->nvn_format, o->levels, (long long)o->off, (long long)(o->off + o->size));
    }
}
extern uint64_t g_tex_frame;   // presents so far, for the packaged textures' last use (vk_tex_sweep)
// Images are kept per storage key until their pool goes, so a texture the game streams into memory another texture had before gets an image of its own and the old one
// stayed: Xenoblade Chronicles 3 streams its field textures through pools that live for good, the device's GPU memory grew by about 470 MB a minute while walking (6.3 GB
// after 20 minutes) and Android's low-memory killer ended the game. A new image takes over: the images of the same pool over its memory that were not looked up in the
// last EVICT_KEEP presents go (their memory now holds another texture; one drawn again is made and filled again). Called with g_img_mu held
enum { EVICT_KEEP = 60 };
static uint64_t g_img_n, g_img_bytes, g_img_evicted, g_img_vkbytes;   // live images and their bytes (guest layout; vkbytes: device memory), images evicted so far (vk_tex_sweep's line)
extern uint64_t g_tex_gen;
#include "gfx_vk_texture_diag.h"
static void img_drop(vkimg_t *im) { if (im->pins) {
    // The native image survives a finalized pool, but its CPU watches must stop before that
    // address can be reused. Orphan lookup never reads the former guest storage again.
    if (im->lin_mem) nvn_dirty_release(im->lin_mem, im->lin_len);
    if (im->packaged && !im->pkg_released && im->pkg_mem) nvn_dirty_release(im->pkg_mem, im->pkg_len);
    im->lin_mem = NULL; im->lin_len = 0; im->pkg_mem = NULL; im->pkg_len = 0; im->pkg_released = 1;
    im->orphan = 1; native_image_changed(im); alias_unlink(im); g_tex_gen++; { extern uint64_t g_tex_gen_why[4]; g_tex_gen_why[0]++; } vk_tex_diag_native(TEX_DIAG_ORPHAN, NULL, im); return;
} vk_lrz_forget(im); if (im->lin_mem) nvn_dirty_release(im->lin_mem, im->lin_len); if (im->packaged && !im->pkg_released && im->pkg_mem) nvn_dirty_release(im->pkg_mem, im->pkg_len); g_img_n--; g_img_bytes -= im->size > 0 ? (uint64_t)im->size : 0; g_img_vkbytes -= im->vkbytes; alias_unlink(im); vk_tex_view_drop_all(im); if (im->sub) vk_defer_free_image_sub(im->img, im->sub); else vk_defer_free_image(im->img, im->mem); free(im); }
// BEGIN native image lifetime API (exercised by offline lifetime regression).
static void native_image_changed(vkimg_t *im) {
    __atomic_store_n(&im->native_view_generation,
        im->orphan ? 0 : __atomic_add_fetch(&g_native_image_generation, 1, __ATOMIC_RELAXED), __ATOMIC_RELEASE);
}
// Retain the largest allocation charged during a pin interval. Promotion can
// defer the former allocation; shrinking must not immediately release its charge.
static void native_image_resize(vkimg_t *im, uint64_t bytes) {
    pthread_mutex_lock(&g_img_mu);
    if (im->native_pins && bytes > im->native_pin_bytes) {
        __atomic_add_fetch(&g_native_image_pinned_bytes, bytes - im->native_pin_bytes, __ATOMIC_RELAXED);
        im->native_pin_bytes = bytes;
    }
    pthread_mutex_unlock(&g_img_mu);
}
uint64_t vk_native_image_pinned_bytes(void) {
    return __atomic_load_n(&g_native_image_pinned_bytes, __ATOMIC_RELAXED);
}
uint64_t vk_native_image_identity(const vkimg_t *im) {
    return im ? __atomic_load_n(&im->native_view_generation, __ATOMIC_ACQUIRE) : 0;
}
uint64_t vk_native_image_pin(vkimg_t *im) {
    if (!im) return 0;
    pthread_mutex_lock(&g_img_mu);
    uint64_t identity = !im->orphan ? vk_native_image_identity(im) : 0;
    if (identity) {
        im->pins++;
        if (!im->native_pins++) {
            im->native_pin_bytes = im->vkbytes;
            __atomic_add_fetch(&g_native_image_pinned_bytes, im->native_pin_bytes, __ATOMIC_RELAXED);
        }
    }
    pthread_mutex_unlock(&g_img_mu);
    return identity;
}
void vk_native_image_unpin(vkimg_t *im) {
    if (!im) return;
    pthread_mutex_lock(&g_img_mu);
    if (!im->pins || !im->native_pins) die("[vk] unbalanced native image pin");
    if (!--im->native_pins) {
        __atomic_sub_fetch(&g_native_image_pinned_bytes, im->native_pin_bytes, __ATOMIC_RELAXED);
        im->native_pin_bytes = 0;
    }
    if (!--im->pins && im->orphan) img_drop(im);
    pthread_mutex_unlock(&g_img_mu);
}
// END native image lifetime API.
// A render target is also taken over when only the pool tables looked it up in that time. The tables' fill looks up every registered texture ID, so a target whose
// texture the game leaves registered never aged: Ocarina of Time places each frame's targets at changing offsets of one pool and leaves the old textures registered,
// and their images stayed (some 40 more a second while the camera turned, 2.1 GB within 15 seconds, and Android's low-memory killer ended the game). Such a target
// was neither drawn to nor bound for RT_KEEP presents and a new texture is being made over part of its memory at another place, so the game has reused the memory
// (on the console the new target's rendering overwrites the old one's texels; a frame's targets do not overlap each other, so one unused since the last present is dead).
// Its description is remembered (g_reclaimed) so that the next fill does not make the image again from the registration (vk_tex_pool_ok); a bind or a draw to it
// forgets that. A lookup by a fill never evicts (the table being filled may hold the view already)
static __thread int t_pool_fill;
static nvn_hmap g_reclaimed = {.klen = sizeof(akey)}; static uint64_t g_img_reclaimed;   // g_img_mu
enum { RT_KEEP = 2 };
static int rt_stale(const vkimg_t *o, int64_t off, int64_t size) {
    return !t_pool_fill && o->rt_last && !o->packaged && !(o->off == off && o->size == size) && g_tex_frame - o->used_bind >= RT_KEEP && g_tex_frame + 1 - o->rt_last >= RT_KEEP;
}
static void evict_overlaps(uint64_t pool, int64_t off, int64_t size) {
    akey ks[64]; int n = 0;
    for (uint32_t i = 0; i < g_by_key.cap && n < 64; i++) {
        vkimg_t *o = g_by_key.vals[i]; if (!o || o->pins || o->pool != pool || o->off >= off + size || off >= o->off + o->size || (g_tex_frame - o->used < EVICT_KEEP && !rt_stale(o, off, size))) continue;
        memcpy(&ks[n++], g_by_key.keys + (size_t)i * g_by_key.klen, sizeof(akey));
    }
    for (int j = 0; j < n; j++) { vkimg_t *o = nvn_hm_get(&g_by_key, &ks[j]); if (!o) continue;
        if (g_tex_frame - o->used < EVICT_KEEP) {   // (kept until now by the fills alone)
            if (g_reclaimed.n >= 32768) { free(g_reclaimed.keys); free(g_reclaimed.vals); nvn_hm_init(&g_reclaimed, sizeof(akey)); }
            nvn_hm_put(&g_reclaimed, &ks[j], (void *)1); g_img_reclaimed++; }
        nvn_hm_del(&g_by_key, &ks[j]); img_drop(o); g_img_evicted++; }
}
// Snapshot pins are keyed by serial plus the exact storage description. A serial can have
// aliases with different IMAGE flags; releasing its final pin releases every resolved alias.
typedef struct tex_pin_image { akey key; vkimg_t *im; struct tex_pin_image *next; } tex_pin_image;
typedef struct { uint64_t refs; tex_pin_image *images; } tex_pin;
static nvn_hmap g_tex_pins = {.klen = sizeof(uint64_t)};   // g_img_mu
static void tex_storage_key(akey *k, const tex_t *t, const vkfmt_t *f) {
    memset(k, 0, sizeof *k); k->pool = (uint64_t)(uintptr_t)t->pool; k->off = t->off; k->d = t->d;
    (void)f;
    // IMAGE is usage intent, not a different storage allocation. Actual storage use upgrades
    // the shared native image in vk_tex_storage_prepare while preserving its rendered contents.
    k->d.flags &= NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_SPARSE | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_MINIMAL_LAYOUT;
}
// The first-use log (DM_VK_RING_COLD, gfx_vk_exec.c tbl_ring): a 32-bit hash of each image's storage key at its first use (vk_tex_ sets its looked), tagged with its place in the
// log so a reader that was overtaken sees it (vk_fulog_take -1). The ring's waiting IDs that no shader reads are tried again only when their storage is named here
enum { FU_LOG = 16384 };
static _Atomic uint64_t g_fu_log[FU_LOG], g_fu_seq;
static uint32_t akey_h32(const akey *k) {   // (8 bytes at a time)
    const uint8_t *p = (const uint8_t *)k; uint64_t h = 0x9E3779B97F4A7C15ull; size_t i = 0;
    for (; i + 8 <= sizeof *k; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0xff51afd7ed558ccdull; h ^= h >> 29; }
    for (; i < sizeof *k; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    uint32_t r = (uint32_t)(h ^ h >> 32); return r ? r : 1;
}
static void fu_note(const akey *k) { uint64_t s = atomic_fetch_add(&g_fu_seq, 1); atomic_store_explicit(&g_fu_log[s % FU_LOG], (s & 0xffffffffull) << 32 | akey_h32(k), memory_order_release); }
uint64_t vk_fulog_seq(void) { return atomic_load_explicit(&g_fu_seq, memory_order_acquire); }
int vk_fulog_take(uint64_t from, uint64_t to, uint32_t *out, int max) {   // the hashes logged from from to to (n), -1 when they are more than max or the log went past from
    if (to - from > (uint64_t)max || to - from > FU_LOG / 2) return -1;
    int n = 0; for (uint64_t s = from; s < to; s++) { uint64_t e = atomic_load_explicit(&g_fu_log[s % FU_LOG], memory_order_acquire); if ((uint32_t)(e >> 32) != (uint32_t)s) return -1; out[n++] = (uint32_t)e; }
    return n;
}
uint32_t vk_tex_storage_h32(const tex_t *t) { akey k; tex_storage_key(&k, t, vk_fmt(t->d.format)); return akey_h32(&k); }
static tex_pin *tex_pin_get(uint64_t serial) {
    tex_pin *p = nvn_hm_get(&g_tex_pins, &serial);
    if (!p) { p = calloc(1, sizeof *p); if (!p) die("[vk] texture pin allocation failed"); nvn_hm_put(&g_tex_pins, &serial, p); }
    return p;
}
static tex_pin_image *tex_pin_key(tex_pin *p, const akey *key) {
    for (tex_pin_image *i = p->images; i; i = i->next) if (!memcmp(&i->key, key, sizeof *key)) return i;
    tex_pin_image *i = calloc(1, sizeof *i); if (!i) die("[vk] texture pin image allocation failed");
    i->key = *key; i->next = p->images; p->images = i; return i;
}
// g_img_mu held. Pinned old pool contents take precedence over a new image reusing its key.
static vkimg_t *tex_image_find(const tex_t *t, const akey *key, tex_pin_image **pin_out) {
    tex_pin *pin = nvn_hm_get(&g_tex_pins, &t->serial);
    tex_pin_image *p = pin ? tex_pin_key(pin, key) : NULL;
    if (pin_out) *pin_out = p;
    return p && p->im ? p->im : t->pool ? nvn_hm_get(&g_by_key, key) : nvn_hm_get(&g_by_serial, &t->serial);
}
static void tex_image_pin_resolved(tex_pin_image *pin, vkimg_t *im) {
    if (pin && !pin->im) { pin->im = im; im->pins++; }
}
void mtl_tex_snapshot(tex_t *copy, const tex_t *source) {
    *copy = *source; if (!copy->serial) return;
    akey key; tex_storage_key(&key, copy, vk_fmt(copy->d.format));
    pthread_mutex_lock(&g_img_mu); tex_pin *p = tex_pin_get(copy->serial); p->refs++;
    tex_pin_image *i = tex_pin_key(p, &key);
    if (!i->im) { i->im = copy->pool ? nvn_hm_get(&g_by_key, &key) : nvn_hm_get(&g_by_serial, &copy->serial); if (i->im) i->im->pins++; }
    pthread_mutex_unlock(&g_img_mu);
}
void mtl_tex_pin(uint64_t serial) {
    if (!serial) return; pthread_mutex_lock(&g_img_mu);
    tex_pin_get(serial)->refs++; pthread_mutex_unlock(&g_img_mu);
}
void mtl_tex_unpin(uint64_t serial) {
    if (!serial) return; pthread_mutex_lock(&g_img_mu);
    tex_pin *p = nvn_hm_get(&g_tex_pins, &serial);
    if (p && !--p->refs) {
        nvn_hm_del(&g_tex_pins, &serial);
        for (tex_pin_image *i = p->images, *next; i; i = next) { next = i->next;
            if (i->im && !--i->im->pins && i->im->orphan) img_drop(i->im);
            free(i);
        }
        free(p);
    }
    pthread_mutex_unlock(&g_img_mu);
}
static vkimg_t *vk_tex_(const tex_t *t);
// The first-bind list (DM_VK_FIRSTBIND=1, start-up; off by default: not proven, below): the CPU-filled textures a session gave their first use at a real bind, by a content key (their
// description, size and first and last 256 bytes of storage: the same texture in the next session, wherever it is placed), in the order they came, at most FB_MAX,
// kept in DM_ROOT/vk_firstbind.txt (merged with the last one's, newest first). The next session's pool prefetch (gfx_vk_exec.c) makes those textures' first use ahead
// once they are registered, within DM_VK_FIRSTBIND_MB (default 384) bytes in all: Ocarina of Time's world entry made 250-510 ms of first uses in one frame, 170-195 ms
// of it kernel allocations (Odin 3, 2026-11-28). An early first use uploads what the storage holds then, as the bind would; a later CPU write takes the packaged
// re-upload path as before
enum { FB_MAX = 6000 };
static int g_fb_on = -1; static uint64_t *g_fb_rec; static uint32_t *g_fb_at; static int g_fb_nrec; static nvn_hmap g_fb_want = {.klen = 8}; static int g_fb_nwant; static uint64_t g_fb_saved_at;
static pthread_mutex_t g_fb_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t content_key(const tex_t *t) {
    uint64_t h = 0x84222325cbf29ce4ull; const uint32_t d[8] = {(uint32_t)t->d.target, (uint32_t)t->d.format, (uint32_t)t->d.flags, t->d.width, t->d.height, t->d.depth, t->d.levels, (uint32_t)t->d.samples};
    for (int i = 0; i < 8; i++) h = (h ^ d[i]) * 0x100000001b3ull;
    h = (h ^ t->L.size) * 0x100000001b3ull;
    size_t n = t->L.size < 256 ? t->L.size : 256; const uint8_t *p = t->mem;
    for (size_t i = 0; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0xff51afd7ed558ccdull; h ^= h >> 29; }
    if (t->L.size > 512) { p = t->mem + t->L.size - 256; for (size_t i = 0; i < 256; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0xff51afd7ed558ccdull; h ^= h >> 29; } }
    return h ? h : 1;
}
static void fb_path(char *p, size_t n) { const char *r = getenv("DM_ROOT"); snprintf(p, n, "%s/vk_firstbind2.txt", r ? r : "."); }   // (2: the world-entry burst only)
static int fb_on(void) {
    if (g_fb_on >= 0) return g_fb_on;
    pthread_mutex_lock(&g_fb_mu);
    if (g_fb_on < 0) { const char *e = getenv("DM_VK_FIRSTBIND"); int on = e && atoi(e) && getenv("DM_ROOT");   // (off by default: at 192-384 MB the world entry's worst frame stayed 0.65-0.88 s, 2026-11-29)
        if (on) { g_fb_rec = calloc(FB_MAX, sizeof *g_fb_rec); g_fb_at = calloc(FB_MAX, sizeof *g_fb_at); char p[1100]; fb_path(p, sizeof p); FILE *f = fopen(p, "r"); char l[64];
            while (f && fgets(l, sizeof l, f) && g_fb_nwant < FB_MAX) { uint64_t k = strtoull(l, NULL, 16); if (k && !nvn_hm_get(&g_fb_want, &k)) { nvn_hm_put(&g_fb_want, &k, (void *)1); g_fb_nwant++; } }
            if (f) fclose(f); VKLOG("first-bind list: %d textures to make ahead (DM_VK_FIRSTBIND)", g_fb_nwant); }
        __atomic_store_n(&g_fb_on, on, __ATOMIC_RELEASE); }
    pthread_mutex_unlock(&g_fb_mu); return g_fb_on;
}
static void fb_note(const tex_t *t) {   // a real bind's first use of a CPU-filled texture (its storage is mapped: it was just read)
    if (!fb_on() || !t->mem || !t->L.size) return;
    uint64_t k = content_key(t); pthread_mutex_lock(&g_fb_mu); if (g_fb_nrec < FB_MAX) { g_fb_at[g_fb_nrec] = (uint32_t)g_tex_frame; g_fb_rec[g_fb_nrec++] = k; } pthread_mutex_unlock(&g_fb_mu);
}
int vk_fb_active(void) { return fb_on() && g_fb_nwant > 0; }
int vk_fb_wanted(const tex_t *t) { if (!vk_fb_active() || !t->mem || !t->L.size) return 0; uint64_t k = content_key(t); return nvn_hm_get(&g_fb_want, &k) != NULL; }
void vk_fb_poll(void) {   // once a present: the list is written at presents 3,600 and 10,800 (this session's first binds first, then the last list's)
    if (!fb_on() || !(g_tex_frame == 3600 || g_tex_frame == 10800) || g_fb_saved_at == g_tex_frame) return;
    g_fb_saved_at = g_tex_frame;
    pthread_mutex_lock(&g_fb_mu); char p[1100], tmp[1110]; fb_path(p, sizeof p); snprintf(tmp, sizeof tmp, "%s.tmp", p);
    FILE *o = fopen(tmp, "w"); int n = 0; nvn_hmap seen = {.klen = 8};
    // only the burst: the 30-present window with the most first binds (the world's first frames), from 30 presents before it to 90 after; the title's and later ones stay out
    uint32_t best = 0; { enum { NB = 400 }; static int hb[NB]; memset(hb, 0, sizeof hb); for (int i = 0; i < g_fb_nrec; i++) { uint32_t b = g_fb_at[i] / 30; if (b < NB) hb[b]++; }
        int bc = 0; for (int b = 0; b < NB; b++) if (hb[b] > bc) { bc = hb[b]; best = (uint32_t)b * 30; } }
    if (o) { for (int i = 0; i < g_fb_nrec && n < FB_MAX; i++) if (g_fb_at[i] + 30 >= best && g_fb_at[i] <= best + 90 && !nvn_hm_get(&seen, &g_fb_rec[i])) { nvn_hm_put(&seen, &g_fb_rec[i], (void *)1); fprintf(o, "%016llx\n", (unsigned long long)g_fb_rec[i]); n++; }
        FILE *f = fopen(p, "r"); char l[64]; while (f && fgets(l, sizeof l, f) && n < FB_MAX) { uint64_t k = strtoull(l, NULL, 16); if (k && !nvn_hm_get(&seen, &k)) { nvn_hm_put(&seen, &k, (void *)1); fprintf(o, "%016llx\n", (unsigned long long)k); n++; } }
        if (f) fclose(f); fclose(o); rename(tmp, p); }
    pthread_mutex_unlock(&g_fb_mu); VKLOG("first-bind list: %d recorded this session, %d written (DM_VK_FIRSTBIND)", g_fb_nrec, n);
}
// The pool tables (gfx_vk_exec.c tbl_set) bind every registered texture ID, so they must not make a texture's first use out of its being registered: Ocarina of Time registers
// 1,475 packaged textures at a scene load (one 12288x12288 of 290 MB) and frees or remaps the storage of some before their IDs are rewritten; a table fill that looked one up
// uploaded it from pages that were gone (pkg_hash, SIGSEGV on the replay thread). 2: its image has its contents (a real bind looked it up inside a submission; vk_tex bumps
// g_tex_gen at that first use, so the tables are built again with it) and, if packaged, its storage is in a live pool chunk and mapped (mincore over the range, checked again
// when the pools change); 1: no contents yet, and the fill may give it its first use: storage in a live pool chunk, mapped, at most DM_VK_POOL_UPLOAD_MB (16) so no fill hashes
// and deswizzles a huge texture (the 290 MB one waits for a real bind); 0: the dummy. The fill bounds how many first uses it makes (tbl_set), the rest wait for the next submission
static __thread int t_pool_fill; extern uint64_t g_tex_gen; uint32_t vk_pool_gen(void);
void vk_tex_pool_fill(int on) { t_pool_fill = on; }
// DM_VK_POOL_MARK (gfx_vk_exec.c pool read marks): a fill's lookup of an ID no shader read lately leaves its image's last draw (vkimg_t.used) as it was, so the texture
// budget can drop the images of IDs the tables hold but nothing reads; the images of the IDs read are counted as drawn from the marks instead (vk_tex_touch_ids)
static __thread int t_pool_cold;
void vk_tex_pool_cold(int on) { t_pool_cold = on; }
// DM_VK_MAPPED_MEMO (start-up, default on; 0 = as before): a range found mapped is not asked again while the pools stay as they are (vk_pool_gen): mincore over a large
// texture at every fill's look-up was a visible part of the pool tables' time in Ocarina of Time's hitch frames (simpleperf, 2026-11-28). Mapping changes come with pool changes
uint32_t vk_pool_gen(void);
static int range_mapped_(const uint8_t *mem, size_t len);
static int range_mapped(const uint8_t *mem, size_t len) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MAPPED_MEMO"); on = !(e && *e == '0'); }
    if (!on || len < (256u << 10)) return range_mapped_(mem, len);
    enum { MM = 1024 }; static __thread struct { const uint8_t *m; size_t len; uint32_t gen; } memo[MM];
    uint32_t g = vk_pool_gen(); unsigned i = (unsigned)(((uintptr_t)mem >> 12) * 2654435761u) % MM;
    if (memo[i].m == mem && memo[i].len == len && memo[i].gen == g) return 1;
    int ok = range_mapped_(mem, len); if (ok) { memo[i].m = mem; memo[i].len = len; memo[i].gen = g; }
    return ok;
}
static int range_mapped_(const uint8_t *mem, size_t len) {
    uintptr_t a = (uintptr_t)mem & ~(uintptr_t)4095, e = ((uintptr_t)mem + len + 4095) & ~(uintptr_t)4095; size_t np = (e - a) / 4096;
    static __thread unsigned char *vec; static __thread size_t cap;
    if (np > cap) { free(vec); vec = malloc(np); cap = vec ? np : 0; if (!vec) return 0; }
    return mincore((void *)a, e - a, vec) == 0;
}
// A texture only ever read through the pool tables (bindless) never gets the "real bind" the size cap below waits for: Ocarina of Time's Deku Tree floor patches (fragment shader
// 03ab1cfada13bafc, 12 draws) read a 5072x5056 two-channel texture (nvn format 0x4b, 25,644,032 bytes, ID 13855 in one session) only through a handle in their material table; at
// 24.5 MB it was over the 16 MB cap at every fill, it never got an image, its entry stayed the dummy (zeros) and the patches lit to black (the doorway between the two pillars of 2F
// and the dark blob on the floor). With the pool read marks a fill knows the ID was read lately (pool_mark_warm), which is what the cap was standing in for: such an ID takes its
// first use from the fill whatever its size, within the fill's own first-use budget (64 a fill, 64 MB). Without the marks, or with them partial, every ID counts as read and the cap
// stays. DM_VK_POOL_BIG_READ=0 (start-up): the cap for every ID, as before
static __thread int t_pool_read;
void vk_tex_pool_read(int read) { t_pool_read = read; }
static int big_read_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_POOL_BIG_READ"); on = !e || !*e || atoi(e) != 0; } return on; }
int vk_tex_pool_ok(const tex_t *t) {
    if (!t || !t->mem || !t->L.size || t->magic != MAGIC('T', 'E', 'X', 0) || t->d.target == NVN_TEXTURE_TARGET_BUFFER) return 0;
    const vkfmt_t *f = vk_fmt(t->d.format); if (!f) return 0;
    akey k; tex_storage_key(&k, t, f);
    pthread_mutex_lock(&g_img_mu);
    vkimg_t *im = tex_image_find(t, &k, NULL);
    int looked = im && __atomic_load_n(&im->looked, __ATOMIC_ACQUIRE), pk = im && im->packaged, orphan = im && im->orphan; uint32_t ck = im ? im->pool_ck : 0;
    int reclaimed = !im && t->pool && g_reclaimed.n && nvn_hm_get(&g_reclaimed, &k);
    pthread_mutex_unlock(&g_img_mu);
    if (reclaimed) return 0;   // a render target whose memory a newer texture took (evict_overlaps): the dummy until it is bound or drawn to again
    if (orphan) return looked ? 2 : 0;   // a queued snapshot has native contents, not CPU storage
    if (!vk_pool_holding((uint64_t)(uintptr_t)t->mem, t->L.size)) return 0;   // CPU reads may cross chunks of the live logical pool
    uint32_t g = vk_pool_gen();
    if (looked) {
        if (!pk || ck == g) return 2;
        if (!range_mapped(t->mem, t->L.size)) return 0;
        pthread_mutex_lock(&g_img_mu); if ((t->pool ? nvn_hm_get(&g_by_key, &k) : nvn_hm_get(&g_by_serial, &t->serial)) == im) im->pool_ck = g; pthread_mutex_unlock(&g_img_mu);
        return 2;
    }
    static long cap = -1; if (cap < 0) { const char *e = getenv("DM_VK_POOL_UPLOAD_MB"); cap = (e ? atol(e) : 16) << 20; }
    if ((long)t->L.size > cap) {
        if (!t_pool_read || !big_read_on()) return 0;
        static int n; if (n++ < 8) VKLOG("pool tables: texture %ux%u nvn format %#x (%.1f MB, over the %ld MB first-use cap) is read by a shader through the tables: given its first use there (DM_VK_POOL_BIG_READ)",
                                         t->d.width, t->d.height, t->d.format, t->L.size / 1048576.0, cap >> 20);
    }
    return range_mapped(t->mem, t->L.size) ? 1 : 0;
}
void vk_tex_touch_ids(const int *ids, int n) {   // (each looked up as vk_tex_pool_ok does: registry first, then the image under its lock; an ID without an image is passed over)
    for (int i = 0; i < n; i++) { const view_t *v = NULL; const tex_t *t = NULL;
        if (!vk_tex_by_id(ids[i], &v, &t) || !t || t->magic != MAGIC('T', 'E', 'X', 0) || t->d.target == NVN_TEXTURE_TARGET_BUFFER) continue;
        const vkfmt_t *f = vk_fmt(t->d.format); if (!f) continue;
        akey k; tex_storage_key(&k, t, f);
        pthread_mutex_lock(&g_img_mu); vkimg_t *im = tex_image_find(t, &k, NULL); if (im) im->used = g_tex_frame; pthread_mutex_unlock(&g_img_mu); }
}
vkimg_t *vk_tex(const tex_t *t) { extern int g_prof_on; extern uint64_t g_prof_ns[8]; struct timespec a, b; if (g_prof_on) clock_gettime(CLOCK_MONOTONIC, &a);
    vkimg_t *im = vk_tex_(t); if (g_prof_on) { clock_gettime(CLOCK_MONOTONIC, &b); g_prof_ns[1] += (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec)); } return im; }
// predict_rest (gfx_vk_exec.c): what begin_pass would take for a render target, without making its image or view: the image when it exists (pkey_fill reads
// its fdz mark), the attachment view's format by vk_tex_view_as's rules for an attachment, the samples and the aspect. 0: not a drawable texture
int vk_rt_predict(const tex_t *t, const view_t *vw, VkFormat *fmt, uint32_t *samples, VkImageAspectFlags *aspect, vkimg_t **img_out) {
    *img_out = NULL;
    if (!t || !t->serial || t->magic != MAGIC('T', 'E', 'X', 0)) return 0;
    const vkfmt_t *tf = vk_fmt(t->d.format); if (!tf || t->d.target == NVN_TEXTURE_TARGET_BUFFER) return 0;
    akey k; tex_storage_key(&k, t, tf);
    pthread_mutex_lock(&g_img_mu); vkimg_t *im = t->pool ? nvn_hm_get(&g_by_key, &k) : nvn_hm_get(&g_by_serial, &t->serial); pthread_mutex_unlock(&g_img_mu);
    const vkfmt_t *f = vw && vw->set_format ? vk_fmt(vw->format) : tf; if (!f) f = tf;
    VkFormat ifmt = im ? im->fmt : tf->vk; VkImageAspectFlags ia = im ? im->aspect : aspect_of(tf);
    VkFormat v = im && im->promoted ? im->fmt : f->vk;
    if ((ia & ~VK_IMAGE_ASPECT_COLOR_BIT) || (f->compressed || f->dec) != (tf->compressed || tf->dec) || (f->dec && f->dbpp != tf->dbpp)) v = ifmt;
    if (im && im->fixed_fmt && v != im->fmt && v != srgb_twin(im->fmt) && v != im->fmt_cls[0] && v != im->fmt_cls[1]) v = im->fmt;
    *fmt = v; *samples = t->d.samples > 1 ? t->d.samples : 1; *aspect = ia; *img_out = im;
    return 1;
}
static vkimg_t *vk_tex_(const tex_t *t) {
    if (!t || !t->serial || t->magic != MAGIC('T', 'E', 'X', 0)) return NULL;
    const vkfmt_t *f = vk_fmt(t->d.format);
    if (!f) { VKRED_ONCE(14, "texture format %#x has no Vulkan counterpart here (first case %ux%u target %d)", t->d.format, t->d.width, t->d.height, t->d.target); return NULL; }
    if (t->d.target == NVN_TEXTURE_TARGET_BUFFER) return NULL;   // buffer textures: texel buffer views of the pool (vk_tex_view)
    akey k; tex_storage_key(&k, t, f);   // every use of the same storage shares rendered contents
    int keyed = t->pool != NULL;
    pthread_mutex_lock(&g_img_mu);
    tex_pin_image *pinned = NULL;
    vkimg_t *im = tex_image_find(t, &k, &pinned);
    if (!im) {
        // DM_VK_IMG_UNLOCKED (start-up, default on; 0 = as before): the image and its memory are made with g_img_mu released (vkCreateImage and a kernel
        // allocation took up to 78-102 ms under it in Ocarina of Time's village, the game's texture registrations and snapshots waiting behind). The makers of
        // images still go one at a time (g_img_new_mu, taken before g_img_mu), so the steps of one creation keep their order against every other creation: the
        // evictions and the budget run under the lock as before, the new image is published under it, and the look-up is made again after each reacquire (a
        // lock holder in between only reads the tables, pins, drops or evicts: none of that puts an image under this key, so the second look-up finds none)
        int unl = img_unlocked_on(); uint64_t lp0 = g_lp_on > 0 ? lp_now() : 0, lp1 = 0, lp2 = 0;
        if (unl) { pthread_mutex_unlock(&g_img_mu); pthread_mutex_lock(&g_img_new_mu); pthread_mutex_lock(&g_img_mu); im = tex_image_find(t, &k, &pinned); }
        if (!im) {
            extern int g_prof_on; extern uint64_t g_prof2_ns[8]; struct timespec pa, pb; if (g_prof_on) clock_gettime(CLOCK_MONOTONIC, &pa);   // (DM_VK_PROF_SLOW: evictions and the budget, prof2[6])
            if (keyed) evict_overlaps(k.pool, t->off, (int64_t)t->L.size);
            if (keyed && !t_pool_fill && g_reclaimed.n && nvn_hm_get(&g_reclaimed, &k)) nvn_hm_del(&g_reclaimed, &k);
            if (vk_sub_open()) vk_img_budget_make_room(t->L.size);   // (the texture budget: the least recently drawn go once the GPU is past this submission)
            if (g_prof_on) { clock_gettime(CLOCK_MONOTONIC, &pb); __atomic_add_fetch(&g_prof2_ns[6], (uint64_t)((pb.tv_sec - pa.tv_sec) * 1000000000ll + (pb.tv_nsec - pa.tv_nsec)), __ATOMIC_RELAXED); }
            if (lp0) lp1 = lp_now();
            vkimg_t *nim;
            if (unl) { pthread_mutex_unlock(&g_img_mu); nim = img_new(t, f, 0, VK_FORMAT_UNDEFINED); pthread_mutex_lock(&g_img_mu); im = tex_image_find(t, &k, &pinned);
                       if (im && nim) { static int nd; if (nd++ < 8) VKLOG("[RED] image creation outside the lock: an image appeared under the key meanwhile (made again, the new one freed)");
                                        if (nim->sub) vk_defer_free_image_sub(nim->img, nim->sub); else vk_defer_free_image(nim->img, nim->mem); free(nim); nim = NULL; } }
            else nim = img_new(t, f, 0, VK_FORMAT_UNDEFINED);
            if (lp0) lp2 = lp_now();
            if (!im) {
                im = nim; if (!im) { pthread_mutex_unlock(&g_img_mu); if (unl) pthread_mutex_unlock(&g_img_new_mu); return NULL; }
                im->pool = k.pool; im->off = t->off; im->size = (int64_t)t->L.size; im->flags = t->d.flags; g_img_n++; g_img_bytes += t->L.size; g_img_vkbytes += im->vkbytes;
                if (keyed) { alias_link(im); nvn_hm_put(&g_by_key, &k, im); } else nvn_hm_put(&g_by_serial, &t->serial, im);
            }
            if (lp0 && lp2 - lp0 >= 5000000) { static int nl; if (nl++ < 60) VKLOG("lock profile: an image creation took %.2f ms: %.2f in evictions and the budget, %.2f making the image and its memory (%ux%u nvn format %#x, %.1f MB, %s)",
                (lp2 - lp0) / 1e6, (lp1 - lp0) / 1e6, (lp2 - lp1) / 1e6, t->d.width, t->d.height, t->d.format, im->vkbytes / 1048576.0, unl ? "outside the lock" : "under the lock"); }
        }
        if (unl) pthread_mutex_unlock(&g_img_new_mu);
    }
    tex_image_pin_resolved(pinned, im);
    if (!(t_pool_fill && t_pool_cold)) im->used = g_tex_frame;
    if (!t_pool_fill) im->used_bind = g_tex_frame; int orphan = im->orphan;
    pthread_mutex_unlock(&g_img_mu);
    // A finalized pool no longer supplies CPU bytes. A queued snapshot retains its native contents.
    if (orphan) return im;
    if (!vk_sub_open()) return __atomic_load_n(&im->looked, __ATOMIC_ACQUIRE) ? im : NULL;   // looked up outside a submission (present): nothing can be recorded, a new image has no contents yet
    if (unc_rule()) vcs_unc_drop(cpu_unc_dropped);   // taken uncompressed textures over storage the GPU wrote since: GPU textures from now on (nvn_mtl.m cpu_unc_drop)
    int first = !__atomic_exchange_n(&im->looked, 1, __ATOMIC_ACQ_REL);   // its first use is the first lookup inside a submission, not its creation (which may have been outside one)
    if (first) fu_note(&k);   // (the first-use log: the ring's cold waiting IDs of this storage are tried again)
    if (first && !t_pool_fill) { g_tex_gen++; { extern uint64_t g_tex_gen_why[4]; g_tex_gen_why[1]++; } vk_tex_diag_native(TEX_DIAG_FIRST_USE, t, im); }   // the pool tables (gfx_vk_exec.c tbl_set) bind only images with contents: a real bind's first use has them built again with this one
    // a texture's first use: written by the CPU since it was registered (profile tex_dirty_upload), it is CPU-written from now on, as at nvn_mtl.m's first resolution;
    // otherwise only a later nvn_ft_poll pass finds it, and its first draws read zeros
    int nvn_ft_written(const tex_t *);
    // a texture over a movie decoder's picture slot: the GPU converts the decoded picture into it (movie_zc_vk.c); nothing is taken from its storage (the host no longer writes it)
    // DM_VK_LIN_DIAG=1 (start-up): which path each linear texture takes at its first use (Ocarina of Time's movie planes stayed black)
    static int lin_diag = -1; if (lin_diag < 0) { const char *e = getenv("DM_VK_LIN_DIAG"); lin_diag = e && atoi(e); }
    int zc_hit = t->mem && zc_tex_refresh(im, t->mem, t->L.size);
    int lin_hit = !zc_hit && t->mem && lin_copy(im, t, f);
    if (lin_diag && first && t->mem && (linear_storage(t) || (t->d.width >= 960 && t->d.height >= 540))) { VkBuffer b_; VkDeviceSize o_;
        VKLOG("linear texture ser=%llu %ux%u nvn format %#x flags %#x stride %u size %llu mem %p pool flags %#x: %s (zc slot %s, pool buffer %s, levels %u layers %u bpb %u)",
              (unsigned long long)t->serial, t->d.width, t->d.height, t->d.format, t->d.flags, t->d.stride, (unsigned long long)t->L.size, (const void *)t->mem, t->pool ? t->pool->flags : 0,
              zc_hit ? "zero-copy slot" : lin_hit ? "lin_copy from the pool buffer" : packaged_tex(t) ? "packaged (CPU re-upload)" : nvn_ft_written(t) ? "dirty at first use" : "GPU-only image (nothing uploads it)", zc_tex_wants(t->mem, t->L.size) ? "yes" : "no",
              vk_buf_at((uint64_t)(uintptr_t)t->mem, t->L.size, &b_, &o_) ? "yes" : "NO", im->levels, im->layers, f ? f->bpb : 0); }
    if (zc_hit) { if (first && im->layout != VK_IMAGE_LAYOUT_GENERAL) vk_tex_prepare(vk_upload_cmd(), im); }
    else if (lin_hit) { if (first && !t_pool_fill) fb_note(t); }
    else if (t->mem && (packaged_tex(t) || (first && (nvn_ft_written(t) || cpu_content_tex(t, f))))) {
        im->pkg_used = g_tex_frame;
        if (!im->packaged) { im->packaged = 1; pkg_upload(im, t, f); if (first && !t_pool_fill) fb_note(t); }
        else {
            uint64_t now = nvn_dirty_now();
            if (im->pkg_sparse) { if (nvn_sparse_since(t->pool, (uint64_t)(uintptr_t)t->mem, t->L.size, im->pkg_vgen, im->pkg_stamp)) pkg_upload(im, t, f); }   // mapped or written since
            else if (now != im->pkg_seen && nvn_dirty_since_span(im->pkg_span, t->mem, t->L.size, im->pkg_stamp)) {   // pages written since the upload
                // The GPU wrote the image since (a compute shader's image stores, a copy, a render) and its storage still holds the bytes of the upload: the writes were around
                // it on shared pages, and an upload would put the CPU's bytes over the GPU's. Monster Hunter Rise's spot light profiles (512x1x64 R16F, written by a compute
                // shader into memory the game had zeroed) were uploaded again as zeros at presents 60 and 1079: every spot light's profile read 0 and the faces lit only by
                // those lights (the character maker, cutscenes) came out black
                // The same holds without a GPU write: the image has the upload's bytes and so has the storage (a write beside it on a shared page, or its protection was
                // given up while it was idle: vk_tex_sweep). Zelda Ocarina of Time uploaded about 1,570 textures (455 MB) again with unchanged bytes entering the world
                if (pkg_hash(t->mem, t->L.size) == im->pkg_hash) { nvn_dirty_protect(t->mem, t->L.size); im->pkg_stamp = nvn_dirty_now(); im->pkg_released = 0;
                    static uint64_t nk; if (!im->gpu_w) { nk++; if (!(nk & (nk - 1))) VKLOG("packaged textures whose pages read as written with their bytes as uploaded: %llu kept without an upload so far", (unsigned long long)nk); }
                    else { static int nl; if (nl++ < 16) VKLOG("texture %ux%u nvn format %#x at %p: its pages were written, its bytes are as uploaded and the GPU wrote it: kept", t->d.width, t->d.height, t->d.format, (const void *)t->mem); } }
                else pkg_upload(im, t, f);
            }
            im->pkg_seen = now;
        }
    } else if (first) vk_tex_prepare(vk_upload_cmd(), im);
    return im;
}
// Binding as an image establishes storage usage even when the NVN texture builder omitted IMAGE.
// Keep the storage-key object and all CPU/GPU ownership metadata. Only its native allocation/views change;
// prior descriptors retain the old handles until the submission fence, and subsequent lookups see the copy.
int vk_tex_storage_prepare(const tex_t *t, const view_t *view) {
    tex_t snapshot = *t; view_t selected; if (view) { selected = *view; view = &selected; }
    t = &snapshot;   // registrations are thread-local scratch; ending a pass may perform other lookups
    const vkfmt_t *f = vk_fmt(t->d.format), *vf = vk_fmt(view && view->set_format ? view->format : t->d.format);
    if (!f || !vf || (vf->vk != f->vk && !storage_view_compatible(f, vf))) {
        VKRED_ONCE(174, "storage view format %#x is incompatible with texture format %#x", view && view->set_format ? view->format : t->d.format, t->d.format); return 0;
    }
    vkimg_t *im = vk_tex(t);
    if (!im) return 0;
    VkFormatProperties vp; vkGetPhysicalDeviceFormatProperties(V.pd, vf->vk, &vp);
    // A supported compatible view uses the original bits. Only an unsupported numeric base-format view takes the float promotion.
    VkFormat pv = vf->vk == f->vk ? storage_promote(f) : VK_FORMAT_UNDEFINED;
    int numeric_promoted = pv && im->promoted && im->fmt == pv;
    if (!(vp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && !pv) {
        VKRED_ONCE(161, "storage binding view format %d cannot support image stores (base %d)", vf->vk, f->vk); return 0;
    }
    int native = !im->promoted && im->fmt == f->vk && (!im->fixed_fmt || vf->vk == im->fmt || vf->vk == im->fmt2) &&
        (vf->vk == im->fmt || (im->cflags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT));
    if ((im->usage & VK_IMAGE_USAGE_STORAGE_BIT) && (numeric_promoted || (native && (vp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)))) return 1;
    if (im->aspect != VK_IMAGE_ASPECT_COLOR_BIT || (im->fmt != f->vk && !im->promoted)) {
        VKRED_ONCE(161, "storage binding format %d cannot support requested view %d", im->fmt, vf->vk); return 0;
    }
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, im->fmt, &fp);
    // Called in a preflight for every stage before any descriptors are collected or a new render pass begins.
    // The main command buffer places the copy after earlier rendering; the upload buffer would copy too soon.
    vk_end_pass_land();
    vkimg_t *next = img_new(t, f, VK_IMAGE_USAGE_STORAGE_BIT, vf->vk);
    if (!next) return 0;
    VkCommandBuffer cb = vk_cmd();
    vk_tex_prepare(cb, im); vk_tex_prepare(cb, next); vk_img_barrier_all(cb);
    int blit = next->fmt != im->fmt; VkFormatProperties np; vkGetPhysicalDeviceFormatProperties(V.pd, next->fmt, &np);
    if (blit && (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(np.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || im->samples > 1)) { blit = -1; VKRED_ONCE(173, "image promoted for image stores (format %d → %d): its contents could not be blitted over, it starts from zeros", im->fmt, next->fmt); }
    for (uint32_t level = 0; level < im->levels && blit >= 0; level++) {
        uint32_t w = im->w >> level, h = im->h >> level, d = im->d >> level; w = w ? w : 1; h = h ? h : 1; d = d ? d : 1;
        if (blit) { VkImageBlit r = {{im->aspect, level, 0, im->layers}, {{0, 0, 0}, {(int32_t)w, (int32_t)h, (int32_t)d}}, {im->aspect, level, 0, im->layers}, {{0, 0, 0}, {(int32_t)w, (int32_t)h, (int32_t)d}}};
            vkCmdBlitImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, next->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r, VK_FILTER_NEAREST); continue; }
        VkImageCopy copy = {{im->aspect, level, 0, im->layers}, {0, 0, 0},
                           {im->aspect, level, 0, im->layers}, {0, 0, 0}, {w, h, d}};
        vkCmdCopyImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, next->img, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    }
    vk_img_barrier_all(cb);
    vk_tex_view_drop_all(im);
    if (im->full) { vk_defer_free_view(im->full); im->full = VK_NULL_HANDLE; }
    if (im->sub) vk_defer_free_image_sub(im->img, im->sub); else vk_defer_free_image(im->img, im->mem);
    native_image_resize(im, next->vkbytes);
    g_img_vkbytes -= im->vkbytes; g_img_vkbytes += next->vkbytes;
    im->img = next->img; im->mem = next->mem; im->sub = next->sub; im->usage = next->usage; im->cflags = next->cflags;
    im->layout = next->layout; im->fixed_fmt = next->fixed_fmt; im->fmt2 = next->fmt2; im->vkbytes = next->vkbytes; im->fmt = next->fmt; im->promoted = next->promoted;
    free(next);
    static int noted; if (noted++ < 16) VKLOG("storage binding promoted %ux%u format %d%s (texture serial %llu, nvn format %#x): preserved %u levels, %u layers; usage %#x",
        im->w, im->h, im->fmt, im->promoted ? " (format promoted for image stores)" : "", (unsigned long long)t->serial, t->d.format, im->levels, im->layers, im->usage);
    return 1;
}
// Packaged textures give up their write protection (nvn_dirty_release; drawn again, they are uploaded and protected again) when not drawn for PKG_IDLE presents, and the
// least recently drawn ones beyond that while the protected runs, each splitting its pool's mapping, are more than PKG_RUNS (textures stay protected until the game writes them).
// Textures drawn in the last PKG_KEEP presents keep theirs (released, they would be uploaded again at once). Swept every 300 presents, with the pools whose mapping the
// protection has split most mapped again in one piece (nvn_dirty_defrag: Xenoblade Chronicles 3 went from 43,000 mappings after 25 minutes of walking, toward the kernel's
// limit of 65,530, to about 17,500)
enum { PKG_IDLE = 1800, PKG_KEEP = 60, PKG_RUNS = 8000 };   // about 60 s and 2 s at 30 fps; at most about 16,000 mappings for the protection
uint64_t g_tex_frame;
typedef struct { uint64_t used; vkimg_t *im; } pkg_age;
static int pkg_age_cmp(const void *a, const void *b) { uint64_t x = ((const pkg_age *)a)->used, y = ((const pkg_age *)b)->used; return x < y ? -1 : x > y; }
void vk_tex_sweep(void) {
    vk_tex_diag_poll();
    if (++g_tex_frame % 300) return;
    uint64_t idle = 0, lru = 0, before = nvn_dirty_released();
    pthread_mutex_lock(&g_img_mu);
    pkg_age *v = NULL; size_t nv = 0, cap = 0;
    for (int m = 0; m < 2; m++) {
        nvn_hmap *h = m ? &g_by_serial : &g_by_key;
        for (uint32_t i = 0; i < h->cap; i++) {
            vkimg_t *im = h->vals[i];
            if (!im || !im->packaged || im->pkg_released || !im->pkg_mem) continue;
            if (g_tex_frame - im->pkg_used >= PKG_IDLE) { nvn_dirty_release(im->pkg_mem, im->pkg_len); im->pkg_released = 1; idle++; continue; }
            if (g_tex_frame - im->pkg_used < PKG_KEEP) continue;
            if (nv == cap) { cap = cap ? cap * 2 : 4096; pkg_age *nw = realloc(v, cap * sizeof *v); if (!nw) break; v = nw; }
            v[nv++] = (pkg_age){im->pkg_used, im};
        }
    }
    { int vk_pool_remap_ro(void *mem, size_t len); int nvn_dirty_defrag(int (*)(void *, size_t)); struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0); int d = nvn_dirty_defrag(vk_pool_remap_ro); clock_gettime(CLOCK_MONOTONIC, &t1); static uint64_t nd;
        if (d && (nd += d) <= 8) VKLOG("dirty-page tracking: %d pool(s) mapped again in one piece in %.1f ms (%llu so far)", d, (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6, (unsigned long long)nd); }
    int runs = nvn_dirty_runs();
    if (runs > PKG_RUNS && nv) {   // the least recently drawn first, in batches, until the runs are well under the budget
        qsort(v, nv, sizeof *v, pkg_age_cmp);
        for (size_t i = 0; i < nv && runs > PKG_RUNS * 3 / 4; ) {
            for (size_t e = i + 256; i < nv && i < e; i++) { nvn_dirty_release(v[i].im->pkg_mem, v[i].im->pkg_len); v[i].im->pkg_released = 1; lru++; }
            runs = nvn_dirty_runs();
        }
    }
    pthread_mutex_unlock(&g_img_mu);
    free(v);
    static uint64_t total; total += idle + lru;
    if (g_tex_frame % 3000 == 0) { uint64_t bu, be, bb, bs, pn, pb, pby, pbb; vk_img_budget_stats(&bu, &be, &bb, &bs); vk_pool_stats(&pn, &pb, &pby, &pbb);
        VKLOG("images: %llu live, %.0f MB of textures (%.0f MB of device memory, budget %.0f MB: %llu evicted, %.0f MB, in %llu sweeps), %llu evicted so far (a newer texture over their memory; %llu of them render targets only the pool tables still looked up); memory pools: %llu chunks (%.2f GB), %llu backed (%.2f GB)",
              (unsigned long long)g_img_n, g_img_bytes / 1048576.0, g_img_vkbytes / 1048576.0, bu / 1048576.0, (unsigned long long)be, bb / 1048576.0, (unsigned long long)bs, (unsigned long long)g_img_evicted, (unsigned long long)g_img_reclaimed,
              (unsigned long long)pn, pby / 1073741824.0, (unsigned long long)pb, pbb / 1073741824.0); }
    if ((idle || lru) && (g_tex_frame % 3000 == 0 || lru)) VKLOG("packaged textures: %llu not drawn for %d presents and %llu least recently drawn released their write protection (%llu pages; %llu so far); %d protected runs",
                    (unsigned long long)idle, PKG_IDLE, (unsigned long long)lru, (unsigned long long)(nvn_dirty_released() - before), (unsigned long long)total, runs);
}
// The keys are gathered first, 64 a pass, then deleted (a delete rehashes the table): a rescan from the start after each delete went over the whole table once per image,
// under the lock the replay's texture lookups take, for each of the pools Pokémon Scarlet drops while a capture loads
void vk_tex_drop_pool(const void *pool) {   // the pool is finalized: its textures' images go once the GPU is done with them
    pthread_mutex_lock(&g_img_mu);
    for (int n = 64; n == 64;) {
        akey ks[64]; n = 0;
        for (uint32_t i = 0; i < g_by_key.cap && n < 64; i++) {
            if (!g_by_key.vals[i]) continue;
            memcpy(&ks[n], g_by_key.keys + (size_t)i * g_by_key.klen, sizeof ks[n]);
            if (ks[n].pool == (uint64_t)(uintptr_t)pool) n++;
        }
        for (int j = 0; j < n; j++) { vkimg_t *im = nvn_hm_get(&g_by_key, &ks[j]); if (!im) continue; nvn_hm_del(&g_by_key, &ks[j]); img_drop(im); }
    }
    pthread_mutex_unlock(&g_img_mu);
}
// CPU-written textures (WriteTexels / a dirty first use): packaged from now on
static nvn_hmap g_cpu_written = {.klen = sizeof(uint64_t)}; static pthread_mutex_t g_cw_mu = PTHREAD_MUTEX_INITIALIZER;
void mtl_tex_cpu_written(const tex_t *t) { if (!t->serial) return; pthread_mutex_lock(&g_cw_mu); nvn_hm_put(&g_cpu_written, &t->serial, (void *)1); pthread_mutex_unlock(&g_cw_mu); }
void mtl_tex_linear_cpu_written(const tex_t *t) { mtl_tex_cpu_written(t); }   // hle_nvn.c WriteTexels into a linear texture: uploaded again by rows of its stride, as any CPU write
// Linear textures (LINEAR) in a pool are their storage on the Switch: the CPU writes the pool memory and the GPU reads it (Metal's tex_linear makes them on the pool buffer).
// Hades II rasterizes its glyphs on the CPU into a 1024x1216 R8 IMAGE|LINEAR atlas (pool CPU_UNCACHED|GPU_CACHED, no flush, no WriteTexels) and decodes its Bink movies
// into linear planes: as GPU-only images of zeros all text, the title art and the movies were blank. A Vulkan image cannot be bound to the pool's memory (a dedicated
// AHardwareBuffer import, bound to its buffer), so each upload command buffer that a submission's draws need it in copies it from the pool buffer on the GPU (lin_copy).
// The packaged path (CPU upload, re-upload on written pages) is the fallback; as the only path the page faults of the CPU's writes cost Hades II about 120 a frame and
// 2 million while loading. Not LINEAR_RENDER_TARGET: the GPU draws into those, and a copy from storage would replace what it drew
static int linear_tex(const tex_t *t) { return t->pool && (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) == NVN_TEXTURE_FLAGS_LINEAR; }
// lin_copy takes LINEAR_RENDER_TARGET textures too: Super Mario Bros. Wonder's CPU writes its sky's four 64x1 RGBA16F gradients straight into such textures (NVN flags 0x40)
// that nothing draws into, and as GPU-only images of zeros the sky drew diagonal bands of saturated colour over every level. What the GPU draws into one (gpu_w) stays, as for a
// cleared or copied linear texture, until the CPU writes its storage again. The packaged path (linear_tex) still leaves them out: a re-upload there would replace a drawing
static int linear_storage(const tex_t *t) { return t->pool && (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)); }
extern uint64_t g_up_gen;
static int lin_copy(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {   // 1 = the image holds its storage as of this upload buffer
    if (im->promoted || !linear_storage(t) || im->levels != 1 || im->d != 1 || im->layers != 1 || f->bw > 1 || f->bh > 1 || !f->bpb || im->aspect != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    size_t stride = t->d.stride ? t->d.stride : (size_t)im->w * f->bpb; VkBuffer b; VkDeviceSize o;
    if (stride % f->bpb || stride < (size_t)im->w * f->bpb || !vk_buf_at((uint64_t)(uintptr_t)t->mem, (uint64_t)stride * (im->h - 1) + (uint64_t)im->w * f->bpb, &b, &o) || o % f->bpb) return 0;
    // the GPU wrote it (a clear, a copy, a storage write): it holds that until the CPU writes its storage again, which its pages, set read-only, tell
    size_t len = stride * (im->h - 1) + (size_t)im->w * f->bpb;
    if (im->gpu_w && !im->lin_mem) { nvn_dirty_protect(t->mem, len); im->lin_stamp = nvn_dirty_now(); im->lin_span = nvn_dirty_span(t->mem, len); im->lin_mem = t->mem; im->lin_len = len; return 1; }
    if (im->gpu_w) { if (!nvn_dirty_since_span(im->lin_span, t->mem, len, im->lin_stamp)) return 1; nvn_dirty_release(im->lin_mem, im->lin_len); im->lin_mem = NULL; im->gpu_w = 0; im->lin_gen = 0; }
    VkCommandBuffer cb = vk_upload_cmd();
    if (im->lin_gen == g_up_gen) return 1;
    im->lin_gen = g_up_gen;
    vk_img_barrier_all(cb);   // after the reads of earlier submissions
    if (im->layout != VK_IMAGE_LAYOUT_GENERAL) vk_tex_prepare(cb, im);
    VkBufferImageCopy r = {o, (uint32_t)(stride / f->bpb), 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {im->w, im->h, 1}};
    vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    return 1;
}
// A texture the CPU filled before its first use, as nxnative's tex_cpu_content (nvn_mtl.m) takes it: a sampled block-compressed texture (BC and ASTC are not colour-renderable, so
// data in its storage at first use is the CPU's), or an uncompressed 3D texture with none of the flags below (upstream 6a16b7d3, #1050: Xenoblade Chronicles 3's particle steering
// fields, 10x10x10 RGBA8 and RGBA16F, flags 0; as GPU textures of zeros every send-off particle moved along (-1, -1, -1)). It is made CPU-written: uploaded now, again when its pages
// change. The compressed case was missing here: Xenoblade Chronicles 3's particle sprites (the husks' 128x128 BC7 sRGB, flags 0) were images of zeros, so the particle
// pixel shader read alpha 0 and discarded every pixel (no red husk particles, no send-off ones). A pool the CPU cannot access is filled from its storage once in the same way, as the
// Mac's tex_init_fill does (the game cannot write it again). DM_NVN_STORAGE_FIRST_USE=0 turns this off
static int mem_any(const uint8_t *p, uint64_t n) {   // whether any byte is non-zero (stops at the first)
    uint64_t i = 0, v;
    for (; i + 8 <= n; i += 8) { memcpy(&v, p + i, 8); if (v) return 1; }
    for (; i < n; i++) if (p[i]) return 1;
    return 0;
}
// Uncompressed 2D textures (port of nvn_mtl.m tex_cpu_content / mtl_tex_cpu_rewritten, upstream #1390 / e2b76d4e via #1604, #1558): NVN has no flag that tells one from a render
// target, but storage the GPU has not written holds only what the CPU wrote, so there such a texture is taken from its storage at first use too, and once the GPU writes that storage
// it becomes a GPU texture again (gfx_vk_cpu_storage.c). Ocarina of Time's terrain tiles' height (260x260 R32F) and blend / hole (RGBA8) maps, which the CPU fills in the pool its
// normal maps are drawn into, were images of zeros (holes, wrong materials); Mario Kart World's terrain patches likewise. On the Mac this holds for every game; here it is on for the
// profiles that ask the host to follow CPU texture writes (tex_dirty_upload or tex_flush_upload), so other games (Donkey Kong Bananza, Welcome Tour) keep the rule they were tuned
// with, as the GPU-written spans it needs protect render-target pages. DM_NVN_STORAGE_UNC=1 / 0 (start-up) turns it on / off for any game
static int unc_rule(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_NVN_STORAGE_UNC"); on = e && *e ? *e != '0' : (DM_GAME_TEX_DIRTY_UPLOAD || DM_GAME_TEX_FLUSH_UPLOAD);
                  if (on) VKLOG("uncompressed textures over storage the GPU has not written are taken from their storage (tex_dirty_upload / tex_flush_upload, DM_NVN_STORAGE_UNC)"); }
    return on;
}
static int tex_unc(const tex_t *t, const vkfmt_t *f) { return f && !f->compressed && t->d.target != NVN_TEXTURE_TARGET_3D; }   // the uncompressed 2D kind, which the GPU can render into
// Whether the texture's storage can be what the host takes its content from (nvn_mtl.m tex_storage_ok)
static int tex_storage_ok(const tex_t *t, const vkfmt_t *f, int unc) {
    if (!t->mem || !t->pool || t->has_layout || t->d.samples > 1 || t->d.target == NVN_TEXTURE_TARGET_BUFFER) return 0;
    if (unc && (!f || f->depth || f->stencil || (t->d.flags & (NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_VIDEO_DECODE)))) return 0;   // not what only the GPU or a decoder fills
    if (t->pool->flags & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL)) return 0;
    return !((t->d.flags & (NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_SPARSE))
             || ((t->d.flags & NVN_TEXTURE_FLAGS_IMAGE) && !(f && f->compressed)));
}
static void cpu_unc_take(const tex_t *t) { vcs_unc_take(t->serial, (uintptr_t)t->mem, (uintptr_t)t->mem + t->L.size); }
// Probe (logging only), where unc_rule is off: an uncompressed 2D texture whose storage the CPU flushed (nvnMemoryPoolFlushMappedRange, hle_nvn.c nvn_flushed) or that lies
// in a CPU_UNCACHED pool, with data in it at its first use, starts as zeros here. droidplay-core 4a9f4ec6b fills such a texture once from its storage (Breath of the Wild's sky
// table); whether any of our games has one, the first 8 say (DM_NVN_STORAGE_UNC=1 takes them from storage). At most 4096 textures are looked at
static void unc_fill_probe(const tex_t *t, const vkfmt_t *f) {
    static int checked, logged; int nvn_flushed(const void *p, uint64_t n);
    if (logged >= 8 || checked >= 4096 || !tex_storage_ok(t, f, 1)) return;
    if (!(t->pool->flags & NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED) && !nvn_flushed(t->mem, t->L.size)) return;
    checked++;
    if (vcs_owned((uintptr_t)t->mem, (uintptr_t)t->mem + t->L.size) || !mem_any(t->mem, t->L.size)) return;
    logged++; VKLOG("[probe] texture %ux%u nvn format %#x at %p (pool flags %#x): its storage %s and holds data at its first use, but it starts as zeros (no fill from storage: DM_NVN_STORAGE_UNC=1 takes it)",
                    t->d.width, t->d.height, t->d.format, (const void *)t->mem, t->pool->flags, t->pool->flags & NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED ? "is CPU_UNCACHED" : "was flushed by the CPU");
}
static int cpu_content_unc(const tex_t *t, const vkfmt_t *f) {   // first use, uncompressed 2D (above)
    if (!unc_rule()) { unc_fill_probe(t, f); return 0; }
    if (!tex_storage_ok(t, f, 1)) return 0;
    if (vcs_owned((uintptr_t)t->mem, (uintptr_t)t->mem + t->L.size) || !mem_any(t->mem, t->L.size)) return 0;
    static int n; if (n++ < 8) VKLOG("texture %ux%u nvn format %#x at %p (pool flags %#x): uncompressed, written by the CPU before its first use in storage the GPU has not written: uploaded from its storage",
                                     t->d.width, t->d.height, t->d.format, (const void *)t->mem, t->pool->flags);
    mtl_tex_cpu_written(t); cpu_unc_take(t);
    return 1;
}
static int cpu_content_tex(const tex_t *t, const vkfmt_t *f) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_NVN_STORAGE_FIRST_USE"); on = !e || atoi(e) != 0; }
    if (on && tex_unc(t, f) && t->d.target != 2) return cpu_content_unc(t, f);
    if (!on || !t->pool || t->has_layout || !(f->compressed || t->d.target == 2) || t->d.samples > 1) return 0;
    if (t->pool->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) return 0;
    if (t->d.flags & (NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_SPARSE)) return 0;
    if (!mem_any(t->mem, t->L.size)) return 0;
    static int n; if (n++ < 8) VKLOG("texture %ux%ux%u nvn format %#x at %p (pool flags %#x): the CPU filled it before its first use: uploaded from its storage", t->d.width, t->d.height, t->d.depth, t->d.format, (const void *)t->mem, t->pool->flags);
    mtl_tex_cpu_written(t);
    return 1;
}
static int packaged_tex(const tex_t *t) {
    if (t->has_layout || linear_tex(t) || sparse_tex(t)) return 1;
    pthread_mutex_lock(&g_cw_mu); int r = nvn_hm_get(&g_cpu_written, &t->serial) != NULL; pthread_mutex_unlock(&g_cw_mu);
    return r;
}
// A GPU write into a texture's storage is recorded (render target, clear, copy, shader image): uncompressed textures over it are no longer taken from storage (nvn_mtl.m)
void mtl_tex_gpu_written(const tex_t *t) {
    if (!unc_rule() || !t || !t->mem || !t->L.size || !t->pool || (t->pool->flags & (NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_VIRTUAL))) return;
    vcs_gpu_written((uintptr_t)t->mem, (uintptr_t)t->mem + t->L.size);
}
static void cpu_unc_dropped(uint64_t serial) {   // vcs_unc_drop: the GPU wrote its storage; it keeps the content it has and CPU writes are no longer uploaded
    pthread_mutex_lock(&g_cw_mu); nvn_hm_del(&g_cpu_written, &serial); pthread_mutex_unlock(&g_cw_mu);
    static int nl; if (nl++ < 8) VKLOG("storage the GPU writes: an uncompressed texture taken from it is a GPU texture from now on (serial %llu)", (unsigned long long)serial);
}
// nvn_ft_poll (hle_nvn.c, tex_dirty_upload): the CPU wrote the pages of a registered texture after its first use (nvn_mtl.m mtl_tex_cpu_rewritten). A texture whose storage can hold
// its content is taken from it; an uncompressed 2D one not while the GPU has written that storage and the CPU has not rewritten it since (MTL_REWRITE_GPU_NOW: asked again at the
// CPU's next write). Any other texture is left to the GPU when the GPU can render into it (uncompressed), else uploaded
int mtl_tex_cpu_rewritten(const tex_t *t) {
    const vkfmt_t *f = vk_fmt(t->d.format); int unc = tex_unc(t, f);
    if (tex_storage_ok(t, f, unc)) {
        if (unc && vcs_owned((uintptr_t)t->mem, (uintptr_t)t->mem + t->L.size)) return MTL_REWRITE_GPU_NOW;
        mtl_tex_cpu_written(t);
        if (unc) cpu_unc_take(t);
        return MTL_REWRITE_UPLOADED;
    }
    // nvn_mtl.m asks the host texture's usage (render target or shader write). Here the question is answered by what the GPU has done: storage the GPU wrote (vcs: a render, a clear,
    // a copy, an image store) keeps the texture the GPU's until the CPU rewrites it; storage the GPU never wrote holds only what the CPU put there, whatever the texture's flags.
    // Ocarina of Time's movie planes (1920x1080 R8 + 960x540 RG8, NVN flags COMPRESSIBLE, so outside tex_storage_ok) are filled by nn::codec's CPU reads of the decoded pictures and
    // never rendered into: as "GPU-owned" they stayed black
    if (!(f && f->compressed) && vcs_owned((uintptr_t)t->mem, (uintptr_t)t->mem + t->L.size)) return MTL_REWRITE_GPU_NOW;
    mtl_tex_cpu_written(t);
    return MTL_REWRITE_UPLOADED;
}
void vk_cpu_storage_gone(uint64_t lo, uint64_t hi) { vcs_range_gone((uintptr_t)lo, (uintptr_t)hi); }   // a pool chunk goes (gfx_vk_core.c mtl_pool_del)
void mtl_tex_init(const tex_t *t) { (void)t; }
// A released serial's mark goes once no queued job can still bind it: under asynchronous replay (nvn_jobs_queued, hle_nvn.c) a texture Finalized between submit and replay is still
// drawn by that submission, whose first use of it decides its content, and a mark deleted at once would have made it a GPU-only image of zeros there. The deletion waits for the
// replay of the first job queued after the release (vk_tex_release_drain, from vk_exec_reset); without a replay thread it is at once
uint64_t nvn_jobs_queued(void); uint64_t nvn_replaying_job(void);
typedef struct { uint64_t serial, seq; } cwrel_t;
static cwrel_t *g_cwrel; static int g_ncwrel, g_capcwrel;   // under g_cw_mu
void mtl_tex_release(tex_t *t) {   // images belong to their storage key, dropped with the pool; the serial's CPU-written mark goes (serials are never reused: kept, the table grew by one entry per CPU-written texture made)
    if (!t->serial) return;
    uint64_t seq = nvn_jobs_queued();
    pthread_mutex_lock(&g_cw_mu);
    if (!seq) nvn_hm_del(&g_cpu_written, &t->serial);
    else if (nvn_hm_get(&g_cpu_written, &t->serial)) {
        if (g_ncwrel == g_capcwrel) { g_capcwrel = g_capcwrel ? 2 * g_capcwrel : 256; g_cwrel = realloc(g_cwrel, sizeof *g_cwrel * (size_t)g_capcwrel); if (!g_cwrel) die("[vk] texture release list allocation failed"); }
        g_cwrel[g_ncwrel++] = (cwrel_t){t->serial, seq};
    }
    pthread_mutex_unlock(&g_cw_mu);
}
void vk_tex_release_drain(void) {   // the replay thread, at each submission (vk_exec_reset): the releases made before the job being replayed was queued
    uint64_t job = nvn_replaying_job(); if (!job) return;
    pthread_mutex_lock(&g_cw_mu);
    int o = 0; for (int i = 0; i < g_ncwrel; i++) { if (g_cwrel[i].seq < job) nvn_hm_del(&g_cpu_written, &g_cwrel[i].serial); else g_cwrel[o++] = g_cwrel[i]; }
    g_ncwrel = o;
    pthread_mutex_unlock(&g_cw_mu);
}
int mtl_tex_gpu_owned(uint64_t serial) { (void)serial; return 0; }

// ---------------- views ----------------
typedef struct vview { VkImageView v; VkImageViewType type; VkFormat fmt; uint32_t lv0, nlv, ly0, nly; VkComponentMapping swz; VkImageAspectFlags aspect; int attach; struct vview *next; } vview;   // attach: an attachment view (its usage differs from a sampling view's)
static nvn_hmap g_views = {.klen = sizeof(vkimg_t *)};   // vkimg_t* → vview list
static pthread_mutex_t g_view_mu = PTHREAD_MUTEX_INITIALIZER;
extern uint64_t g_tex_gen;
// The images whose views went, in order (gfx_vk_exec.c tbl_ring rewrites only the pool table entries that held one). vk_droplog_take: those after position from, -1 when
// more went than the log or the caller holds; *to is the log's end either way
enum { DROPLOG_N = 16384 }; static const void *g_droplog[DROPLOG_N]; static uint64_t g_droplog_seq;
uint64_t vk_droplog_seq(void) { return __atomic_load_n(&g_droplog_seq, __ATOMIC_ACQUIRE); }
int vk_droplog_take(uint64_t from, const void **out, int max, uint64_t *to) {
    pthread_mutex_lock(&g_view_mu); uint64_t end = g_droplog_seq; int n = -1;
    if (end - from <= DROPLOG_N && end - from <= (uint64_t)max) { n = 0; for (uint64_t i = from; i < end; i++) out[n++] = g_droplog[i % DROPLOG_N]; }
    pthread_mutex_unlock(&g_view_mu); *to = end; return n;
}
static void vk_tex_view_drop_all(vkimg_t *im) {
    pthread_mutex_lock(&g_view_mu);
    im->last_view = NULL;
    native_image_changed(im);
    g_droplog[g_droplog_seq % DROPLOG_N] = im; __atomic_store_n(&g_droplog_seq, g_droplog_seq + 1, __ATOMIC_RELEASE);
    vview *v = nvn_hm_get(&g_views, &im); g_tex_gen++; { extern uint64_t g_tex_gen_why[4]; g_tex_gen_why[2]++; } vk_tex_diag_native(TEX_DIAG_VIEW_DROP, NULL, im);
    while (v) { vview *n = v->next; vk_defer_free_view(v->v); free(v); v = n; }
    nvn_hm_del(&g_views, &im);
    pthread_mutex_unlock(&g_view_mu);
}
static VkComponentSwizzle swz_comp(int nvn) {   // NVN swizzle enum: 0 zero 1 one 2 R 3 G 4 B 5 A
    switch (nvn) { case 0: return VK_COMPONENT_SWIZZLE_ZERO; case 1: return VK_COMPONENT_SWIZZLE_ONE; case 2: return VK_COMPONENT_SWIZZLE_R; case 3: return VK_COMPONENT_SWIZZLE_G; case 4: return VK_COMPONENT_SWIZZLE_B; default: return VK_COMPONENT_SWIZZLE_A; }
}
static VkComponentSwizzle apply(VkComponentSwizzle outer, const VkComponentMapping *inner, VkComponentSwizzle self) {   // outer picks a channel of what inner produces
    if (outer == VK_COMPONENT_SWIZZLE_IDENTITY) outer = self;
    switch (outer) {
    case VK_COMPONENT_SWIZZLE_R: return inner->r == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_R : inner->r;
    case VK_COMPONENT_SWIZZLE_G: return inner->g == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_G : inner->g;
    case VK_COMPONENT_SWIZZLE_B: return inner->b == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_B : inner->b;
    case VK_COMPONENT_SWIZZLE_A: return inner->a == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_A : inner->a;
    default: return outer;
    }
}
static VkComponentMapping sample_swizzle(const VkComponentMapping *format, const tex_t *t, const view_t *v, int attachment) {
    if (attachment) return (VkComponentMapping){0};
    // NVN view selectors override texture selectors; both refer to the NVN
    // format's channels. Applying the texture first composes two selectors
    // and can turn a requested mask channel into a different component.
    int sw[4];
    if (v && v->set_swizzle) for (int c=0;c<4;c++) sw[c]=v->swz[c];
    else if (t->set_swz) for (int c=0;c<4;c++) sw[c]=(t->swz>>(3*c))&7;
    else return *format;
    return (VkComponentMapping){
        apply(swz_comp(sw[0]),format,VK_COMPONENT_SWIZZLE_R),
        apply(swz_comp(sw[1]),format,VK_COMPONENT_SWIZZLE_G),
        apply(swz_comp(sw[2]),format,VK_COMPONENT_SWIZZLE_B),
        apply(swz_comp(sw[3]),format,VK_COMPONENT_SWIZZLE_A)};
}
// Passive diagnostic: first sixteen distinct normally selected views of one native size.
// Called with g_view_mu held; it neither resolves resources nor changes cache behavior.
static int view_log_size_parse(const char *s, uint32_t *w, uint32_t *h) {
    uint32_t v[2]={0};
    if(!s||!*s)return 0;
    for(int i=0;i<2;i++){
        if(*s<'0'||*s>'9')return 0;
        while(*s>='0'&&*s<='9'){
            unsigned d=(unsigned)(*s++-'0');
            if(v[i]>(UINT32_MAX-d)/10u)return 0;
            v[i]=v[i]*10u+d;
        }
        if(!v[i])return 0;
        if(i==0&&*s++!='x')return 0;
    }
    if(*s)return 0;
    *w=v[0];*h=v[1];return 1;
}
static void view_log_selected(const tex_t *t,const view_t *v,const vkimg_t *im,
                              int dim,int arrayed,int kind,const vview *native,int cached) {
    static int init;static uint32_t width,height;
    static VkImageView seen[16];static unsigned nseen;
    if(!init){init=1;view_log_size_parse(getenv("DM_VK_VIEW_LOG_SIZE"),&width,&height);}
    if(!width||nseen>=16||im->w!=width||im->h!=height)return;
    for(unsigned i=0;i<nseen;i++)if(seen[i]==native->v)return;
    seen[nseen++]=native->v;
    unsigned flags=v?((unsigned)!!v->set_format|((unsigned)!!v->set_target<<1)|((unsigned)!!v->set_levels<<2)|
        ((unsigned)!!v->set_layers<<3)|((unsigned)!!v->set_swizzle<<4)|((unsigned)!!v->set_dsmode<<5)):0;
    VKLOG("view selected: cached=%d serial=%llu pool=%p off=%#llx texture_target=%d image=%p extent=%ux%ux%u native_format=%u native_type=%u native_target=%d native_layers=%u native_levels=%u samples=%u request_dim=%d request_arrayed=%d view_kind=%d view=%p type=%u format=%u mip=%u+%u layers=%u+%u aspect=%#x view_flags=%#x requested_target=%d requested_format=%d requested_mip=%u+%u requested_layers=%u+%u",
        cached,(unsigned long long)t->serial,(void*)t->pool,(unsigned long long)t->off,t->d.target,
        (void*)im->img,im->w,im->h,im->d,(unsigned)im->fmt,(unsigned)im->vtype,im->target,im->layers,im->levels,im->samples,
        dim,arrayed,kind,(void*)native->v,(unsigned)native->type,(unsigned)native->fmt,
        native->lv0,native->nlv,native->ly0,native->nly,(unsigned)native->aspect,flags,
        v?v->target:0,v?v->format:0,v?v->base_level:0,v?v->nlevels:0,v?v->min_layer:0,v?v->nlayers:0);
}
__thread VkFormat vk_view_fmt; __thread uint32_t vk_view_layers;
VkImageView vk_tex_view(const tex_t *t, const view_t *vw, int dim, int arrayed, int view_kind, vkimg_t **img_out) {
    return vk_tex_view_as(t, vw, dim, arrayed, view_kind, img_out, 0);
}
VkImageView vk_tex_view_as(const tex_t *t, const view_t *vw, int dim, int arrayed, int view_kind, vkimg_t **img_out, VkFormat vfmt) {
    int as_attachment = view_kind == 1, storage = view_kind == 2;
    vkimg_t *im = vk_tex(t); if (img_out) *img_out = im;
    if (!im) return VK_NULL_HANDLE;
    if (storage && !(im->usage & VK_IMAGE_USAGE_STORAGE_BIT)) { VKRED_ONCE(162, "storage image used without successful preflight"); return VK_NULL_HANDLE; }
    if (as_attachment) { im->wseq = ++g_wseq; im->gpu_w = 1; } else if (im->novl) alias_check(im);
    vk_watch(im, as_attachment ? "attachment" : "sampled or image");
    if (!as_attachment) { void vk_texdump_note(vkimg_t *im); vk_texdump_note(im); }
    const vkfmt_t *f = vk_fmt(vw && vw->set_format ? vw->format : t->d.format); if (!f) f = vk_fmt(t->d.format);
    uint32_t lv0 = vw && vw->set_levels ? vw->base_level : 0, nlv = vw && vw->set_levels ? vw->nlevels : im->levels - lv0;
    if (lv0 >= im->levels) lv0 = im->levels - 1; if (!nlv || lv0 + nlv > im->levels) nlv = im->levels - lv0;
    // a 3D image drawn into: the view's layers are depth slices of its level (the image is 2D-array compatible). Xenoblade Chronicles 3 renders its 16x16x16 colour grading
    // LUT one slice per pass through 2D views at layers 0-15; clamped to the image's one layer, every slice went to slice 0, and the graded title sky came out flat blue
    uint32_t nlay = as_attachment && im->vtype == VK_IMAGE_VIEW_TYPE_3D ? (im->d >> lv0 ? im->d >> lv0 : 1) : im->layers;
    uint32_t ly0 = vw && vw->set_layers ? vw->min_layer : 0, nly = vw && vw->set_layers ? vw->nlayers : nlay - ly0;
    if (ly0 >= nlay) ly0 = nlay - 1; if (!nly || ly0 + nly > nlay) nly = nlay - ly0;
    int target = vw && vw->set_target ? vw->target : im->target;
    VkImageViewType type = vtype_of(target);
    // what the shader declares wins over the object's target (a 2D render target sampled as an array, a cube face read as 2D)
    if (dim != 0xff && !as_attachment) {
        VkImageViewType want = dim == 0 ? (arrayed ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D) : dim == 1 ? (arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D) :
                               dim == 2 ? VK_IMAGE_VIEW_TYPE_3D : dim == 3 ? (arrayed ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE) : type;
        if (want == VK_IMAGE_VIEW_TYPE_2D && type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) nly = 1;
        if (want == VK_IMAGE_VIEW_TYPE_CUBE || want == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
            // Returning a 2D view for a cube shader bypassed tex_desc_for's typed dummy. The saved creation flag also requires a square,
            // single-sample 2D image; having six layers alone is insufficient. Check the selected range before either view cache can keep a wrong type.
            if (!(im->cflags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) || nly < 6 || (want == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY && nly % 6)) {
                // A 2D image of fewer than six layers, never made a cube, is a 2D descriptor in a cube slot, not a lost cube: a uniform-controlled branch leaves the input unused or
                // reads a placeholder (Welcome Tour binds a 1x1 one-layer texture in a cube slot as the Joy-Con 2 (L) Area loads). The typed dummy, the zero cube, is a defined read where
                // a 2D view was a type mismatch; informational, as on Metal (nvn_mtl.m tex_fit). A cube-compatible image or a 6-layer array whose range is not whole cubes stays red
                if (!(im->cflags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) && im->layers < 6 && (im->vtype == VK_IMAGE_VIEW_TYPE_2D || im->vtype == VK_IMAGE_VIEW_TYPE_2D_ARRAY)) {
                    static int noted; if (!noted++) VKLOG("cube binding fallback: a %ux%u 2D image of %u layers has no cube view; zero cube bound (the shader may leave this input unused)", im->w, im->h, im->layers);
                    return VK_NULL_HANDLE;
                }
                VKRED_ONCE(106, "cube view refused: image %ux%ux%u layers %u cflags %#x, levels %u+%u range %u+%u type %d", im->w, im->h, im->d, im->layers, im->cflags, lv0, nlv, ly0, nly, want);
                return VK_NULL_HANDLE;
            }
            if (want == VK_IMAGE_VIEW_TYPE_CUBE) nly = 6;
        } else {
            if (want == VK_IMAGE_VIEW_TYPE_3D && im->d == 1) want = type;
            if ((want == VK_IMAGE_VIEW_TYPE_1D || want == VK_IMAGE_VIEW_TYPE_1D_ARRAY) != (type == VK_IMAGE_VIEW_TYPE_1D || type == VK_IMAGE_VIEW_TYPE_1D_ARRAY)) want = type;
        }
        type = want;
    }
    if (as_attachment) { type = im->layers > 1 && nly > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : (im->vtype == VK_IMAGE_VIEW_TYPE_3D ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D); nlv = 1; }
    if (storage) nlv = 1;   // a storage image view addresses one mip, independent of its sampled-view range
    if (type == VK_IMAGE_VIEW_TYPE_2D || type == VK_IMAGE_VIEW_TYPE_1D || type == VK_IMAGE_VIEW_TYPE_3D) nly = 1;
    VkImageAspectFlags aspect = im->aspect;
    if (aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) && !as_attachment)
        aspect = (!f->depth || t->stencil || (vw && vw->set_dsmode && vw->dsmode == 1)) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;   // (STENCIL8 alone may be stored combined)
    VkComponentMapping swz = sample_swizzle(&f->swz,t,vw,as_attachment || storage);
    VkFormat fmt = im->promoted ? im->fmt : f->vk;   // (a promoted image: its own float format, whatever the view asks; the formats' classes differ)
    const vkfmt_t *imf = vk_fmt(im->nvn_format);   // (a BC format decoded on the CPU counts as compressed: its view keeps the decoded image's format)
    if (im->promoted && (!imf || f->vk != imf->vk)) {
        VKRED_ONCE(175, "a promoted numeric image cannot supply a bit-reinterpreted view (base %d, requested %d)", imf ? imf->vk : 0, f->vk); return VK_NULL_HANDLE;
    }
    // A block-compressed image drawn into through an uncompressed view of its block size (RGBA32UI over BC3: Mario Kart 8 Deluxe's reflection cubes, Tomodachi Life's Mii
    // face pictures) keeps the view's format: the image is BLOCK_TEXEL_VIEW_COMPATIBLE (img_new) for exactly that, one level and one layer a view. Given the image's own
    // BC3 format by the rule below, the attachment was a compressed view, which nothing can draw into: the Mii maker's alternative-face tiles stayed blank (Odin 3, 2026-11-14)
    int block_view = as_attachment && !im->promoted && (im->cflags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) && imf && imf->compressed && !imf->dec &&
                     !f->compressed && !f->dec && f->bpb == imf->bpb && nlv == 1 && nly == 1;
    if (!block_view && ((im->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT) || (f->compressed || f->dec) != (imf->compressed || imf->dec) || (f->dec && f->dbpp != imf->dbpp))) fmt = im->fmt;   // depth views and block-size changes keep the image's format
    // a storage view in the integer class of the shader's declaration (vfmt, the caller's texel size): identity swizzle, as an image takes no channel mapping. Only where the
    // image allows it: its format list (fixed_fmt) names it, else the image is MUTABLE_FORMAT
    if (vfmt && !as_attachment && !im->promoted && im->aspect == VK_IMAGE_ASPECT_COLOR_BIT && (!im->fixed_fmt || vfmt == im->fmt_cls[0] || vfmt == im->fmt_cls[1])) { fmt = vfmt; swz = (VkComponentMapping){0}; }
    if (im->fixed_fmt && fmt != im->fmt && fmt != srgb_twin(im->fmt) && fmt != im->fmt_cls[0] && fmt != im->fmt_cls[1]) { fmt = im->fmt; static int n; if (n++ < 8) VKLOG("[RED] view format %d of a format-listed image (%d, DM_VK_UBWC): the image's own used", f->vk, im->fmt); }
    { static int vlog_en = -1; if (vlog_en < 0) { const char *e = getenv("DM_VK_VIEW_LOG_SIZE"); vlog_en = e && *e ? 1 : 0; }
      vview *lv = !vlog_en ? (vview *)im->last_view : NULL;
      if (lv && lv->type == type && lv->fmt == fmt && lv->lv0 == lv0 && lv->nlv == nlv && lv->ly0 == ly0 && lv->nly == nly && lv->aspect == aspect && lv->attach == view_kind && !memcmp(&lv->swz, &swz, sizeof swz)) {
          vk_view_fmt = fmt; vk_view_layers = nly; return lv->v;
      } }
    pthread_mutex_lock(&g_view_mu);
    vview *head = nvn_hm_get(&g_views, &im);
    for (vview *v = head; v; v = v->next)
        if (v->type == type && v->fmt == fmt && v->lv0 == lv0 && v->nlv == nlv && v->ly0 == ly0 && v->nly == nly && v->aspect == aspect && v->attach == view_kind && !memcmp(&v->swz, &swz, sizeof swz)) { im->last_view = v; view_log_selected(t,vw,im,dim,arrayed,view_kind,v,1); pthread_mutex_unlock(&g_view_mu); vk_view_fmt = fmt; vk_view_layers = nly; return v->v; }
    VkImageViewUsageCreateInfo uci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, NULL, 0};
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, fmt, &fp);
    uci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (storage) { if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) { pthread_mutex_unlock(&g_view_mu); VKRED_ONCE(163, "storage view format %d is unsupported", fmt); return VK_NULL_HANDLE; } uci.usage = VK_IMAGE_USAGE_STORAGE_BIT; }
    else if (as_attachment) uci.usage = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0) | (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0);
    else if ((im->usage & VK_IMAGE_USAGE_STORAGE_BIT) && (t->d.flags & NVN_TEXTURE_FLAGS_IMAGE) && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) uci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &uci, 0, im->img, type, fmt, swz, {aspect, lv0, nlv, ly0, nly}};
    VkImageView view; VkResult r = vkCreateImageView(V.dev, &ci, NULL, &view);
    if (r) { pthread_mutex_unlock(&g_view_mu); VKRED_ONCE(15, "vkCreateImageView failed (%d): type %d format %d levels %u+%u layers %u+%u of image %ux%ux%u", r, type, fmt, lv0, nlv, ly0, nly, im->w, im->h, im->layers); return VK_NULL_HANDLE; }
    vview *nv = calloc(1, sizeof *nv); *nv = (vview){view, type, fmt, lv0, nlv, ly0, nly, swz, aspect, view_kind, head};
    nvn_hm_put(&g_views, &im, nv);
    im->last_view = nv;
    view_log_selected(t,vw,im,dim,arrayed,view_kind,nv,0);
    pthread_mutex_unlock(&g_view_mu);
    vk_view_fmt = fmt; vk_view_layers = nly;
    return view;
}

// ---------------- texture / sampler ID tables ----------------
// A registration as the replay of each submission sees it. NVN's texture pool is memory the GPU reads as it runs, and a game rewrites an ID once the work
// that used it is done; with the replay on its own thread (DM_NVN_ASYNC) a submission is replayed after the game has gone on, and Xenoblade Chronicles 3
// rewrites about 90 IDs a second with other textures: a frame replayed late drew with the next frame's textures (whole-screen garbage while the camera
// turned). So each registration keeps the number of replay jobs queued when it was made, and a job sees the newest one made before it was queued
// (nvn_jobs_queued / nvn_replaying_job, gfx/nvn/hle_nvn.c); without a replay thread that is always the newest. TREG_OLD older ones per ID, kept for IDs rewritten
enum { TREG_OLD = 3 };
typedef struct { tex_t t; view_t v; uint8_t ok, has_v; uint64_t seq; } treg_ver;
typedef struct treg_history { treg_ver v; uint64_t until; struct treg_history *next; } treg_history;
typedef struct { treg_ver cur; treg_ver *old; treg_history *history; uint32_t history_next; _Atomic uint32_t vs; } treg_t;   // old: TREG_OLD earlier versions, newest first (allocated at the first rewrite); vs: cur's write count (odd while written)
// The registry in chunks of TREG_CHUNK entries that never move (it was one array that grew by realloc), so a lookup may read an entry without the lock (vk_tex_by_id)
enum { TREG_CHUNK = 1024, TREG_CHUNKS = (1 << 20) / TREG_CHUNK };
static treg_t *_Atomic g_tregc[TREG_CHUNKS]; static _Atomic int g_ntreg_pub;
static inline treg_t *treg_at(int tid) { treg_t *c = atomic_load_explicit(&g_tregc[tid / TREG_CHUNK], memory_order_acquire); return c ? &c[tid % TREG_CHUNK] : NULL; }
static int g_ntreg, g_tid_max, g_sid_max;   // the registry's entries (g_rmu), and the highest IDs registered (the pool tables' logs, gfx_vk_exec.c tbl_set)
int vk_tex_id_max(void) { return __atomic_load_n(&g_tid_max, __ATOMIC_RELAXED); }
int vk_samp_id_max(void) { return __atomic_load_n(&g_sid_max, __ATOMIC_RELAXED); }
uint64_t g_tex_gen = 1; uint64_t g_tex_gen_why[4];   // bumps by cause: orphan, first use, view drop, registration (logged with the texture table stats)   // changes whenever a texture ID is registered again or views go (gfx_vk_exec.c's per-submission view cache)
uint64_t g_samp_gen = 1;  // changes whenever a sampler ID is registered with other parameters (gfx_vk_exec.c samp_cached and the descriptor set memo)
static samp_par *g_sreg; static uint8_t *g_sreg_ok; static VkSampler *g_samp; static int g_nsreg;
// Samplers as a bind saw them. Super Mario Odyssey hands out sampler IDs from a cache of slots and registers a slot again with other parameters while a command
// buffer it has not submitted yet still binds that ID: the first pass of its bloom (a 400x228 chain, the level read chosen by the sampler's LOD range 0..0) bound a
// sampler that was then registered again as LOD 1..1 to 3..3, and read the chain's previous upsampled level. The bloom came out 2.7 times too strong for that frame:
// the glow around the moon flashed while the camera turned, in about 1% of frames (3 of 332 first passes; issue #42). Every registration that changes an ID's
// parameters counts (g_sregs), each bind records the count when it was made (mtl_samp_seq, hle_nvn.c), and a bind resolves its sampler to the newest version
// registered before it (vk_samp_at): SREG_OLD earlier versions are kept per ID. DM_NVN_SAMP_SNAP=0 (live, gfx_vk_exec.c): the newest, as before
enum { SREG_OLD = 3 };
typedef struct { samp_par p; uint64_t seq; } sreg_ver;
static uint64_t *g_sseq; static sreg_ver *g_sold; static uint64_t g_sregs;   // the current version's count, SREG_OLD older ones per ID (newest first)
// Logical queues can retain a bind recorded before enqueue, then keep it in a
// queue after its job finishes. Job IDs cannot bound these registration sequences.
// Keep immutable CPU parameter history for that opt-in mode until process exit;
// identical registrations below remain a no-op, and VkSamplers still deduplicate
// by parameters. Ascending vectors make old saved bindings logarithmic to resolve.
typedef struct { sreg_ver *v; size_t n, cap; } sreg_history;
static sreg_history *g_shistory;
static void samp_history_append(int sid) {   // g_rmu held, current version still installed
    sreg_history *h = &g_shistory[sid];
    if (h->n == h->cap) {
        size_t cap = h->cap ? h->cap * 2 : 4;
        if (cap < h->cap || cap > SIZE_MAX / sizeof *h->v) die("[vk] sampler history too large");
        sreg_ver *v = realloc(h->v, cap * sizeof *h->v);
        if (!v) die("[vk] sampler history allocation failed");
        h->v = v; h->cap = cap;
    }
    h->v[h->n++] = (sreg_ver){g_sreg[sid], g_sseq[sid]};
}
uint64_t mtl_samp_seq(void) { return __atomic_load_n(&g_sregs, __ATOMIC_ACQUIRE); }
static pthread_mutex_t g_rmu = PTHREAD_MUTEX_INITIALIZER;
// DM_CTL texlist: copy current CPU registration metadata only. The control thread must
// not create native views, resolve replay history, or touch texture storage/GPU work.
void vk_registry_texlist(int target) {
    enum { LIMIT = 256 };
    struct record { int tid; treg_ver value; };
    if (target < NVN_TEXTURE_TARGET_1D || target > NVN_TEXTURE_TARGET_BUFFER) {
        VKLOG("[texlist] unsupported NVN target %d", target); return;
    }
    struct record *records = calloc(LIMIT, sizeof *records);
    if (!records) { VKLOG("[texlist] snapshot allocation failed"); return; }
    unsigned n = 0; int truncated = 0;
    pthread_mutex_lock(&g_rmu);
    for (int tid = 1; tid < g_ntreg; tid++) {
        const treg_ver *v = &treg_at(tid)->cur;
        if (!v->ok || v->t.d.target != target) continue;
        if (n == LIMIT) { truncated = 1; break; }
        records[n++] = (struct record){tid, *v};
    }
    pthread_mutex_unlock(&g_rmu);
    VKLOG("[texlist] current registry target %d: %u entries%s (CPU metadata snapshot; no native image lookup)",
        target, n, truncated ? ", truncated at 256" : "");
    for (unsigned i = 0; i < n; i++) {
        const treg_ver *r = &records[i].value; const tex_t *t = &r->t; const view_t *v = &r->v;
        VKLOG("[texlist] tid=%d ser=%llu seq=%llu target %d %ux%ux%u format %#x levels %u layers %u flags %#x pool %p+%#llx storage %p size %#llx layer_size %#llx block height/depth log2 %u/%u swizzle %d/%#x stencil %d",
            records[i].tid, (unsigned long long)t->serial, (unsigned long long)r->seq, t->d.target,
            t->d.width, t->d.height, t->d.depth, t->d.format, t->d.levels, t->L.layers, t->d.flags,
            (void *)t->pool, (unsigned long long)t->off, (void *)t->mem, (unsigned long long)t->L.size,
            (unsigned long long)t->L.layer_size, t->L.tileH, t->L.tileD, t->set_swz, t->swz, t->stencil);
        if (r->has_v) VKLOG("[texlist] tid=%d view target %d/%u format %d/%#x levels %d/%u+%u layers %d/%u+%u swizzle %d/%u,%u,%u,%u depth-stencil %d/%u",
            records[i].tid, v->set_target, v->target, v->set_format, v->format,
            v->set_levels, v->base_level, v->nlevels, v->set_layers, v->min_layer, v->nlayers,
            v->set_swizzle, v->swz[0], v->swz[1], v->swz[2], v->swz[3], v->set_dsmode, v->dsmode);
    }
    free(records);
}
__attribute__((weak)) uint64_t nvn_jobs_queued(void) { return 0; }
__attribute__((weak)) uint64_t nvn_replaying_job(void) { return 0; }
// Queued jobs retain exact registry snapshots; logical queues may also replay out of order.
// Keep precisely the registration intervals visible to active jobs; never truncate them to TREG_OLD.
// Logical pinning uses the scheduler submit lock; legacy enqueue is atomic under g_rmu, which protects
// lookup and this retention state. Image pins are nested only g_rmu -> g_img_mu.
static struct { uint64_t id, refs, sampler_seq, texture_seq; } *g_registry_jobs;
static uint64_t g_texture_registrations;
static size_t g_registry_njobs, g_registry_capjobs;
static int g_registry_logical;
static uint32_t g_registry_history;   // IDs with retained intervals, encoded as tid+1
static int registry_interval_needed(uint64_t after, uint64_t through) {
    for (size_t i = 0; i < g_registry_njobs; i++) if (g_registry_jobs[i].id > after && g_registry_jobs[i].id <= through) return 1;
    return 0;
}
// g_rmu held: enabling retained jobs also preserves the sampler versions that
// still fit the legacy bind-time ring before the first asynchronous enqueue.
static void registry_history_enable(void) {
    if (!g_shistory && g_nsreg) {
        g_shistory = calloc((size_t)g_nsreg, sizeof *g_shistory);
        if (!g_shistory) die("[vk] sampler history table allocation failed");
        for (int sid = 0; sid < g_nsreg; sid++) {
            const sreg_ver *old = g_sold + (size_t)sid * SREG_OLD;
            size_t n = 0; for (int k = SREG_OLD - 1; k >= 0; k--) if (old[k].seq) n++;
            if (!n) continue;
            sreg_history *h = &g_shistory[sid];
            h->v = malloc(n * sizeof *h->v);
            if (!h->v) die("[vk] sampler history allocation failed");
            h->cap = n;
            for (int k = SREG_OLD - 1; k >= 0; k--) if (old[k].seq) h->v[h->n++] = old[k];
        }
    }
    g_registry_logical = 1;
}
static void registry_job_pin_locked(uint64_t id) {
    registry_history_enable();
    for (size_t i = 0; i < g_registry_njobs; i++) if (g_registry_jobs[i].id == id) { g_registry_jobs[i].refs++; return; }
    if (g_registry_njobs == g_registry_capjobs) {
        size_t cap = g_registry_capjobs ? 2 * g_registry_capjobs : 16;
        if (cap < g_registry_capjobs || cap > SIZE_MAX / sizeof *g_registry_jobs) die("[vk] registry job retention too large");
        void *next = realloc(g_registry_jobs, cap * sizeof *g_registry_jobs); if (!next) die("[vk] registry job retention allocation failed");
        g_registry_jobs = next; g_registry_capjobs = cap;
    }
    g_registry_jobs[g_registry_njobs++] = (__typeof__(*g_registry_jobs)){id, 1, g_sregs, g_texture_registrations};
}
void vk_registry_job_pin(uint64_t id) {
    if (!id) return; pthread_mutex_lock(&g_rmu);
    registry_job_pin_locked(id); pthread_mutex_unlock(&g_rmu);
}
// Legacy FIFO publication and registry capture share the registration lock.
// A registration before this boundary belongs to the new job; one after it
// retains the old interval for that job. Caller holds g_job_mu, never g_sub_mu.
uint64_t vk_registry_job_enqueue(uint64_t *counter) {
    pthread_mutex_lock(&g_rmu);
    uint64_t old = __atomic_load_n(counter, __ATOMIC_RELAXED);
    if (old >= (UINT64_C(1) << 63) - 1) die("[vk] asynchronous job ID exhausted");
    uint64_t id = old + 1;
    registry_job_pin_locked(id);   // allocation failure cannot publish an unowned job
    __atomic_store_n(counter, id, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_rmu); return id;
}
// Enqueue sequence is not a registration identity: many rewrites can happen between jobs.
// Unpinned legacy asynchronous jobs have no complete semantic snapshot and cannot reuse tables.
// A pinned job's snapshot does not change while it is replayed (it is unpinned after), so the replay thread keeps the last one it found: the pool table ring asks at
// every draw, and the lock (shared with the game's registering threads) and the walk were a measurable part of the replay (Ocarina of Time, 2026-11-14)
int vk_registry_snapshot(uint64_t *textures, uint64_t *samplers) {
    uint64_t job = nvn_replaying_job(); int ok = 0;
    static __thread uint64_t c_job, c_tex, c_samp;
    if (job && job == c_job) { *textures = c_tex; *samplers = c_samp; return 1; }
    pthread_mutex_lock(&g_rmu);
    if (!job) { *textures = g_texture_registrations; *samplers = g_sregs; ok = 1; }
    else if (g_registry_logical) for (size_t i = 0; i < g_registry_njobs; i++) if (g_registry_jobs[i].id == job) {
        *textures = g_registry_jobs[i].texture_seq; *samplers = g_registry_jobs[i].sampler_seq; ok = 1; break;
    }
    pthread_mutex_unlock(&g_rmu);
    if (ok && job) { c_job = job; c_tex = *textures; c_samp = *samplers; }
    return ok;
}
// g_rmu held. Pool samplers have no per-bind sequence, so use their enclosing job's snapshot.
// A valid snapshot of zero registrations is distinct from the public API's zero-means-latest.
static int registry_job_sampler_seq(uint64_t *seq) {
    uint64_t job = nvn_replaying_job(); if (!g_registry_logical || !job) return 0;
    for (size_t i = 0; i < g_registry_njobs; i++) if (g_registry_jobs[i].id == job) { *seq = g_registry_jobs[i].sampler_seq; return 1; }
    *seq = 0; return 1;   // an unpinned logical job must not silently see future registrations
}
void vk_registry_job_unpin(uint64_t id) {
    if (!id) return; pthread_mutex_lock(&g_rmu);
    for (size_t i = 0; i < g_registry_njobs; i++) if (g_registry_jobs[i].id == id) {
        if (!--g_registry_jobs[i].refs) g_registry_jobs[i] = g_registry_jobs[--g_registry_njobs];
        break;
    }
    uint32_t *link = &g_registry_history;
    while (*link) {
        treg_t *r = treg_at((int)*link - 1); treg_history **p = &r->history;
        while (*p) { treg_history *h = *p;
            if (registry_interval_needed(h->v.seq, h->until)) p = &h->next;
            else { *p = h->next; if (h->v.ok) mtl_tex_unpin(h->v.t.serial); free(h); }
        }
        if (r->history) link = &r->history_next;
        else { *link = r->history_next; r->history_next = 0; }
    }
    pthread_mutex_unlock(&g_rmu);
}
static void registry_retain(treg_t *r, int tid, uint64_t until) {
    if (!registry_interval_needed(r->cur.seq, until)) return;
    treg_history *h = calloc(1, sizeof *h); if (!h) die("[vk] texture registry history allocation failed");
    h->v = r->cur; h->until = until;
    if (h->v.ok) mtl_tex_snapshot(&h->v.t, &r->cur.t);
    if (!r->history) { r->history_next = g_registry_history; g_registry_history = (uint32_t)tid + 1; }
    h->next = r->history; r->history = h;
}
// The IDs whose registration changed, in order, with the job sequence each was queued at (the replay sees a registration from the jobs after it): gfx_vk_exec.c's ring of
// pool tables rewrites only these in a table that was up to date before them. Written under g_rmu
enum { RLOG_N = 1 << 17 };
static struct { int tid; uint64_t seq; } g_rlog[RLOG_N]; static uint64_t g_rlog_head;
uint64_t vk_reglog_head(void) { pthread_mutex_lock(&g_rmu); uint64_t h = g_rlog_head; pthread_mutex_unlock(&g_rmu); return h; }
// Whether an entry after position p is visible to a job (its sequence below `before`)
int vk_reglog_pending(uint64_t p, uint64_t before) { if (__atomic_load_n(&g_rlog_head, __ATOMIC_ACQUIRE) <= p) return 0;   // (nothing logged since p: no lock)
    pthread_mutex_lock(&g_rmu); int r = p < g_rlog_head && (g_rlog_head - p > RLOG_N || g_rlog[p % RLOG_N].seq < before); pthread_mutex_unlock(&g_rmu); return r; }
// The IDs of the entries after `from` visible to a job (sequence below `before`), at most max: the position reached, or UINT64_MAX when the log no longer holds `from`
// The position up to which every entry is visible to a job (sequence below `before`): entries are in sequence order, so the first one that is not ends them
uint64_t vk_reglog_visible_end(uint64_t before) {
    pthread_mutex_lock(&g_rmu); uint64_t lo = g_rlog_head > RLOG_N ? g_rlog_head - RLOG_N : 0, p = g_rlog_head;
    while (p > lo && g_rlog[(p - 1) % RLOG_N].seq >= before) p--;
    pthread_mutex_unlock(&g_rmu); return p;
}
uint64_t vk_reglog_take(uint64_t from, uint64_t before, int *tids, int max, int *n) {
    pthread_mutex_lock(&g_rmu); *n = 0;
    if (g_rlog_head - from > RLOG_N) { pthread_mutex_unlock(&g_rmu); return UINT64_MAX; }
    uint64_t p = from; while (p < g_rlog_head && *n < max && g_rlog[p % RLOG_N].seq < before) tids[(*n)++] = g_rlog[p++ % RLOG_N].tid;
    pthread_mutex_unlock(&g_rmu); return p;
}
void mtl_reg_tex(int tid, const tex_t *t, const view_t *v) {
    if (tid < 0) return;
    pthread_mutex_lock(&g_rmu);
    uint64_t seq = nvn_jobs_queued();   // same boundary as vk_registry_job_enqueue
    if (tid >= (1 << 20)) { pthread_mutex_unlock(&g_rmu); VKRED_ONCE(347, "texture ID %d past the registry's 1,048,576 entries: not registered", tid); return; }
    while (tid >= g_ntreg) { treg_t *c = calloc(TREG_CHUNK, sizeof *c); if (!c) die("[vk] texture registry allocation failed");
        atomic_store_explicit(&g_tregc[g_ntreg / TREG_CHUNK], c, memory_order_release); g_ntreg += TREG_CHUNK; atomic_store_explicit(&g_ntreg_pub, g_ntreg, memory_order_release); }
    treg_t *r = treg_at(tid);
    // Registering byte-identical texture/view snapshots changes no descriptor. Keep the original
    // seq too: advancing it or pushing a duplicate would hide meaningful history from queued jobs.
    // A full comparison is conservative; differing padding only misses this optimization.
    if (t && r->cur.ok && r->cur.has_v == (v != NULL) && !memcmp(&r->cur.t, t, sizeof *t) && (!v || !memcmp(&r->cur.v, v, sizeof *v))) {
        pthread_mutex_unlock(&g_rmu); return;
    }
    g_tex_gen++; { extern uint64_t g_tex_gen_why[4]; g_tex_gen_why[3]++; } g_texture_registrations++; if (tid > g_tid_max) g_tid_max = tid;
    // DM_VK_ID_LOG (start-up here; gfx_vk_exec.c idlog_note): each registration of the watched ID
    { static int watch = -2, nl; if (watch == -2) { const char *e = getenv("DM_VK_ID_LOG"); watch = e && *e ? atoi(e) : -1; } if (watch >= 0 && watch == tid && nl < 200) { nl++;
        VKLOG("[idlog] registration of id %d (job seq %llu, registration %llu): %ux%ux%u nvn format %#x target %d levels %u flags %#x serial %llu mem %p pool %p+%#llx%s (was serial %llu)", tid, (unsigned long long)seq,
              (unsigned long long)g_texture_registrations, t ? t->d.width : 0, t ? t->d.height : 0, t ? t->d.depth : 0, t ? t->d.format : 0, t ? t->d.target : 0, t ? t->d.levels : 0, t ? t->d.flags : 0,
              t ? (unsigned long long)t->serial : 0ull, t ? (const void *)t->mem : NULL, t ? (const void *)t->pool : NULL, t ? (unsigned long long)t->off : 0ull, v ? " with a view" : "", r->cur.ok ? (unsigned long long)r->cur.t.serial : 0ull); } }
    vk_tex_diag_registration(tid, r->cur.ok ? &r->cur.t : NULL, r->cur.has_v ? &r->cur.v : NULL, t, v, r->cur.seq, seq, g_texture_registrations);
    if (g_registry_logical) registry_retain(r, tid, seq);
    else if (r->cur.ok && seq) {   // keep the one replaced for legacy FIFO jobs queued before this registration
        if (!r->old) r->old = calloc(TREG_OLD, sizeof *r->old);
        if (r->old) { memmove(r->old + 1, r->old, sizeof *r->old * (TREG_OLD - 1)); r->old[0] = r->cur; }
    }
    { uint32_t s = atomic_load_explicit(&r->vs, memory_order_relaxed); atomic_store_explicit(&r->vs, s + 1, memory_order_relaxed); atomic_thread_fence(memory_order_release);   // (vk_tex_by_id's lookups without the lock)
      r->cur.ok = t != NULL; if (t) r->cur.t = *t; r->cur.has_v = v != NULL; if (v) r->cur.v = *v; r->cur.seq = seq;
      atomic_store_explicit(&r->vs, s + 2, memory_order_release); }
    g_rlog[g_rlog_head % RLOG_N].tid = tid; g_rlog[g_rlog_head % RLOG_N].seq = seq; g_rlog_head++;
    pthread_mutex_unlock(&g_rmu);
}
void mtl_set_tex_pool_n(int n) { (void)n; }
static __thread treg_ver t_treg;   // the version a lookup found, copied (the table may be rewritten or grow meanwhile)
// DM_VK_REG_FAST (start-up, default on; 0 = as before): a lookup whose entry's current registration is the one the replaying job sees (registered before it was queued,
// or no job) reads it without the registry lock, as a sequence lock: its copy is kept when the entry's write count is even and the same before and after (else it tries
// again, then takes the lock). The lock is the game's registering threads' too, and a registration holds it while it pins the replaced image (g_img_mu): the replay's
// lookups waited 1.3 s on it in a 72 s Kokiri walk, in stretches of about 40 ms (simpleperf --trace-offcpu, Odin 3, 2026-11-28). A lookup that needs an older version
// (registered after its job was queued) takes the lock and the history as before
static int g_reg_fast = -1; static _Atomic uint64_t g_reg_fast_n, g_reg_slow_n;
static int reg_fast(int tid, uint64_t job) {   // 1: t_treg holds the version (ok in *okp), 0: take the lock
    int n = atomic_load_explicit(&g_ntreg_pub, memory_order_acquire); if (tid <= 0 || tid >= n) return 0;
    treg_t *e = treg_at(tid); if (!e) return 0;
    for (int tries = 0; tries < 4; tries++) {
        uint32_t s0 = atomic_load_explicit(&e->vs, memory_order_acquire); if (s0 & 1) continue;
        uint64_t sq = e->cur.seq; if (job && sq >= job) return 0;
        memcpy(&t_treg, &e->cur, sizeof t_treg); atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&e->vs, memory_order_relaxed) == s0 && t_treg.seq == sq) return 1;
    }
    return 0;
}
void vk_reg_fast_report(void) { if (g_reg_fast > 0) VKLOG("texture registry look-ups (cumulative, DM_VK_REG_FAST): %llu without the lock, %llu with it",
    (unsigned long long)atomic_load(&g_reg_fast_n), (unsigned long long)atomic_load(&g_reg_slow_n)); }
vkimg_t *vk_tex_by_id(int tid, const view_t **view_out, const tex_t **tex_out) {
    uint64_t job = nvn_replaying_job();
    if (g_reg_fast < 0) { const char *e = getenv("DM_VK_REG_FAST"); g_reg_fast = !(e && *e == '0'); }
    if (g_reg_fast && reg_fast(tid, job)) { atomic_fetch_add_explicit(&g_reg_fast_n, 1, memory_order_relaxed);
        if (!t_treg.ok) return NULL;
        if (view_out) *view_out = t_treg.has_v ? &t_treg.v : NULL; if (tex_out) *tex_out = &t_treg.t;
        return (vkimg_t *)1; }
    if (g_reg_fast) atomic_fetch_add_explicit(&g_reg_slow_n, 1, memory_order_relaxed);
    pthread_mutex_lock(&g_rmu);
    const treg_ver *r = tid > 0 && tid < g_ntreg ? &treg_at(tid)->cur : NULL;
    if (r && job && r->seq >= job) {
        if (g_registry_logical) {
            r = NULL;
            for (const treg_history *h = treg_at(tid)->history; h; h = h->next) if (h->v.seq < job && job <= h->until) { r = &h->v; break; }
            // No retained interval means the ID did not exist, or the caller failed to pin its job.
            // Never substitute a future registration for a parked job.
        } else if (treg_at(tid)->old)
            for (int k = 0; k < TREG_OLD; k++) { const treg_ver *o = &treg_at(tid)->old[k]; if (!o->ok) break; r = o; if (o->seq < job) break; }
    }
    int ok = r && r->ok; if (ok) t_treg = *r;
    pthread_mutex_unlock(&g_rmu);
    if (!ok) return NULL;
    if (view_out) *view_out = t_treg.has_v ? &t_treg.v : NULL; if (tex_out) *tex_out = &t_treg.t;
    return (vkimg_t *)1;   // presence only: the caller makes the view with vk_tex_view
}
static VkSamplerAddressMode wrap(int w) {
    switch (w) { case 1: return VK_SAMPLER_ADDRESS_MODE_REPEAT; case 6: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT; case 2: case 3: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
                 case 4: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; }
}
static VkCompareOp cmp_op(int f) { return f >= 1 && f <= 8 ? (VkCompareOp)(f - 1) : VK_COMPARE_OP_ALWAYS; }   // NVN NEVER..ALWAYS = 1..8, Vulkan 0..7 in the same order
static VkSampler make_sampler(const samp_par *p) {
    VkSamplerCustomBorderColorCreateInfoEXT cb = {VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    VkSamplerReductionModeCreateInfo rd = {VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO, NULL, p->reduction == 1 ? VK_SAMPLER_REDUCTION_MODE_MIN : p->reduction == 2 ? VK_SAMPLER_REDUCTION_MODE_MAX : VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE};
    VkSamplerCreateInfo ci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, p->reduction ? &rd : NULL};
    ci.magFilter = p->magf ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.minFilter = p->minf == 1 || p->minf == 3 || p->minf == 5 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.mipmapMode = p->minf == 4 || p->minf == 5 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.addressModeU = wrap(p->ws); ci.addressModeV = wrap(p->wt); ci.addressModeW = wrap(p->wr);
    ci.mipLodBias = p->lod_bias;
    ci.anisotropyEnable = p->aniso > 1.0f; ci.maxAnisotropy = p->aniso > V.max_aniso ? V.max_aniso : p->aniso;
    ci.compareEnable = p->cmp_mode == 1; ci.compareOp = cmp_op(p->cmp_func);
    ci.minLod = p->lod_min; ci.maxLod = p->minf <= 1 ? 0.25f : p->lod_max;   // no mipmap filter: level 0 only (GL's rule)
    int border = ci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || ci.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || ci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    if (border) {
        const float *b = p->border;
        if (b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 1) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        else if (b[0] == 1 && b[1] == 1 && b[2] == 1 && b[3] == 1) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        else if ((b[0] || b[1] || b[2] || b[3]) && V.has_custom_border) {
            ci.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT; memcpy(cb.customBorderColor.float32, b, 16); cb.format = VK_FORMAT_UNDEFINED;
            cb.pNext = (void *)ci.pNext; ci.pNext = &cb;
        }
    }
    VkSampler s; if (vkCreateSampler(V.dev, &ci, NULL, &s)) return VK_NULL_HANDLE;
    return s;
}
volatile int g_vk_samp_log;   // DM_VK_SAMP_LOG=<n> (live, gfx_vk_exec.c x_read): the next n sampler registrations, in time order with the replay's lines
void mtl_reg_samp(int sid, const samp_par *sp) {
    if (sid < 0) return;
    if (g_vk_samp_log > 0) { extern uint64_t g_tex_frame; g_vk_samp_log--; LOG("[vk] sampler registered: id %d lod %g..%g min %d (present %llu, thread %d)", sid, sp->lod_min, sp->lod_max, sp->minf, (unsigned long long)g_tex_frame, (int)gettid()); }
    pthread_mutex_lock(&g_rmu);
    if (sid >= g_nsreg) { int n = sid + 256; g_sreg = realloc(g_sreg, n * sizeof *g_sreg); g_sreg_ok = realloc(g_sreg_ok, n); g_samp = realloc(g_samp, n * sizeof *g_samp);
        g_sseq = realloc(g_sseq, n * sizeof *g_sseq); g_sold = realloc(g_sold, (size_t)n * SREG_OLD * sizeof *g_sold);
        memset(g_sreg_ok + g_nsreg, 0, n - g_nsreg); memset(g_samp + g_nsreg, 0, (n - g_nsreg) * sizeof *g_samp); memset(g_sseq + g_nsreg, 0, (n - g_nsreg) * sizeof *g_sseq);
        memset(g_sold + (size_t)g_nsreg * SREG_OLD, 0, (size_t)(n - g_nsreg) * SREG_OLD * sizeof *g_sold);
        if (nvn_logical_queues_on() || g_registry_logical) {
            sreg_history *history = realloc(g_shistory, (size_t)n * sizeof *history);
            if (!history) die("[vk] sampler history table allocation failed");
            g_shistory = history; memset(g_shistory + g_nsreg, 0, (size_t)(n - g_nsreg) * sizeof *g_shistory);
        }
        g_nsreg = n; }
    if (sid > g_sid_max) g_sid_max = sid;
    if (!g_sreg_ok[sid] || memcmp(&g_sreg[sid], sp, sizeof *sp)) {
        sreg_ver *o = g_sold + (size_t)sid * SREG_OLD;
        if (g_sreg_ok[sid]) {
            if (nvn_logical_queues_on() || g_registry_logical) samp_history_append(sid);
            memmove(o + 1, o, sizeof *o * (SREG_OLD - 1)); o[0] = (sreg_ver){g_sreg[sid], g_sseq[sid]};
        }
        g_sreg[sid] = *sp; g_sreg_ok[sid] = 1; g_samp[sid] = VK_NULL_HANDLE; g_sseq[sid] = __atomic_add_fetch(&g_sregs, 1, __ATOMIC_RELEASE); __atomic_fetch_add(&g_samp_gen, 1, __ATOMIC_RELEASE); }   // samplers are cached by parameters below
    pthread_mutex_unlock(&g_rmu);
}
static nvn_hmap g_samp_cache = {.klen = sizeof(samp_par)};   // samp_par → VkSampler (VkSamplers are never destroyed: few distinct parameter sets)
static const samp_par *samp_at(int sid, uint64_t seq);
static const samp_par *samp_job_at(int sid);
void vk_samp_describe_at(int sid, uint64_t seq, char *out, size_t n) {   // the registered parameters a bind made after seq registrations sees (traces; 0: the newest)
    pthread_mutex_lock(&g_rmu);
    const samp_par *p = seq ? samp_at(sid, seq) : samp_job_at(sid);
    if (p) { snprintf(out, n, "sampler %d: wrap %d %d %d min %d mag %d lod %g..%g bias %g aniso %g cmp %d/%d red %d border %g %g %g %g", sid, p->ws, p->wt, p->wr,
        p->minf, p->magf, p->lod_min, p->lod_max, p->lod_bias, p->aniso, p->cmp_mode, p->cmp_func, p->reduction, p->border[0], p->border[1], p->border[2], p->border[3]); }
    else snprintf(out, n, "sampler %d: not registered (dummy)", sid);
    pthread_mutex_unlock(&g_rmu);
}
void vk_samp_describe(int sid, char *out, size_t n) { vk_samp_describe_at(sid, 0, out, n); }
static const samp_par *samp_at(int sid, uint64_t seq) {   // under g_rmu: the version a bind made after seq registrations sees; NULL when not registered
    if (sid <= 0 || sid >= g_nsreg || !g_sreg_ok[sid]) return NULL;
    if (!seq || g_sseq[sid] <= seq) return &g_sreg[sid];
    if (nvn_logical_queues_on() || g_registry_logical) {
        const sreg_history *h = &g_shistory[sid];
        size_t lo = 0, hi = h->n;
        while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (h->v[mid].seq <= seq) lo = mid + 1; else hi = mid; }
        return lo ? &h->v[lo - 1].p : NULL;   // this ID was not registered yet
    }
    const sreg_ver *o = g_sold + (size_t)sid * SREG_OLD;
    for (int k = 0; k < SREG_OLD; k++) if (o[k].seq && o[k].seq <= seq) return &o[k].p;
    return &g_sreg[sid];   // older than what is kept: the newest
}
// Implicit and bindless sampler IDs have no explicit bind-time sequence. Resolve
// them at this logical job's immutable enqueue snapshot, never a later registration.
static const samp_par *samp_job_at(int sid) {   // g_rmu held
    uint64_t seq = 0;
    if (registry_job_sampler_seq(&seq)) return seq ? samp_at(sid, seq) : NULL;
    return samp_at(sid, 0);
}
VkSampler vk_samp_at(int sid, uint64_t seq, int nearest) {   // the sampler a bind made after seq registrations sees (gfx_vk_exec.c samp_for)
    pthread_mutex_lock(&g_rmu);
    VkSampler s = VK_NULL_HANDLE; const samp_par *q = samp_at(sid, seq);
    if (q) { samp_par p = *q;
        if (nearest) { p.magf = 0; p.minf = p.minf == 1 ? 0 : p.minf == 3 || p.minf == 4 || p.minf == 5 ? 2 : p.minf; p.aniso = 1; p.reduction = 0; }
        if (!(s = nvn_hm_get(&g_samp_cache, &p)) && (s = make_sampler(&p))) nvn_hm_put(&g_samp_cache, &p, s); }
    pthread_mutex_unlock(&g_rmu);
    return s;
}
VkSampler vk_samp_by_id(int sid) {
    pthread_mutex_lock(&g_rmu);
    VkSampler s = VK_NULL_HANDLE; const samp_par *p = samp_job_at(sid);
    if (p) {
        int current = p == &g_sreg[sid];
        if (current) s = g_samp[sid];
        if (!s) { s = nvn_hm_get(&g_samp_cache, p); if (!s) { s = make_sampler(p); if (s) nvn_hm_put(&g_samp_cache, p, s); } if (current) g_samp[sid] = s; }
    }
    pthread_mutex_unlock(&g_rmu);
    return s;
}
// The same sampler without filtering, for integer views: Maxwell reads integer texels unfiltered whatever the sampler says, while Vulkan forbids linear filtering of
// formats without SAMPLED_IMAGE_FILTER_LINEAR (Pokémon Legends: Arceus samples R8_UINT and R32_UINT views with trilinear samplers; the validation layer named them)
VkSampler vk_samp_by_id_nearest(int sid) {   // cached by its parameters, as the samplers themselves
    pthread_mutex_lock(&g_rmu);
    VkSampler s = VK_NULL_HANDLE; const samp_par *q = samp_job_at(sid);
    if (q) {
        samp_par p = *q; p.magf = 0; p.minf = p.minf == 1 ? 0 : p.minf == 3 || p.minf == 4 || p.minf == 5 ? 2 : p.minf; p.aniso = 1; p.reduction = 0;
        if (!(s = nvn_hm_get(&g_samp_cache, &p)) && (s = make_sampler(&p))) nvn_hm_put(&g_samp_cache, &p, s);
    }
    pthread_mutex_unlock(&g_rmu);
    return s;
}
VkSampler vk_dummy_sampler(void) {
    static VkSampler s; if (s) return s;
    samp_par p = {0}; p.magf = 1; p.minf = 1; p.lod_max = 1000; p.aniso = 1; s = make_sampler(&p); return s;
}
// ---------------- dummies: what an unbound slot reads (zeros) ----------------
VkImageView vk_dummy_view(int dim, int arrayed, int ms, int storage, int is_int) {
    static VkImageView cache[4][2][2][2][2]; static vkimg_t *imgs[4][2][2][2]; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    int d = dim == 0 ? 0 : dim == 2 ? 2 : dim == 3 ? 3 : 1; arrayed = !!arrayed; ms = !!ms && d == 1; storage = !!storage; is_int = !!is_int;
    pthread_mutex_lock(&mu);
    VkImageView v = cache[d][arrayed][ms][storage][is_int];
    if (!v) {
        vkimg_t **pi = &imgs[d][ms][storage][is_int];
        if (!*pi) {
            tex_t t; memset(&t, 0, sizeof t); t.magic = MAGIC('T', 'E', 'X', 0); t.serial = 1;
            t.d.format = is_int ? 0x27 : 0x25; t.d.width = t.d.height = 1; t.d.depth = d == 3 ? 12 : 6; t.d.levels = 1; t.d.samples = ms ? 4 : 0;
            t.d.target = d == 0 ? 3 : d == 2 ? 2 : d == 3 ? 9 : ms ? 6 : 4; t.d.flags = storage ? NVN_TEXTURE_FLAGS_IMAGE : 0;
            if (d == 2) t.d.depth = 1;
            *pi = img_new(&t, vk_fmt(t.d.format), 0, VK_FORMAT_UNDEFINED);
            VkCommandBuffer cb = vk_upload_cmd(); vk_tex_prepare(cb, *pi);
            VkClearColorValue z = {{0}}; VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
            if (!ms) vkCmdClearColorImage(cb, (*pi)->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg);
        }
        vkimg_t *im = *pi;
        VkImageViewType type = d == 0 ? (arrayed ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D) : d == 2 ? VK_IMAGE_VIEW_TYPE_3D : d == 3 ? (arrayed ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE) : (arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D);
        uint32_t nly = type == VK_IMAGE_VIEW_TYPE_CUBE ? 6 : type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ? 12 : arrayed ? im->layers : 1;
        VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, im->img, type, im->fmt, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, nly}};
        VKCHK(vkCreateImageView(V.dev, &ci, NULL, &v)); cache[d][arrayed][ms][storage][is_int] = v;
    }
    pthread_mutex_unlock(&mu);
    return v;
}
VkBufferView vk_dummy_tbuf(int storage) {
    static VkBufferView v[2]; static VkBuffer b; static VkDeviceMemory m; storage = !!storage;
    if (v[storage]) return v[storage];
    if (!b) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 65536, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &b)); VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, b, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, b, m, 0));
        void *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)); memset(p, 0, 65536);
    }
    VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, NULL, 0, b, VK_FORMAT_R32_UINT, 0, 65536};
    VKCHK(vkCreateBufferView(V.dev, &ci, NULL, &v[storage]));
    return v[storage];
}
// a buffer texture's texel buffer view over its pool (cached by texture contents: the registered copy). One at an offset that is not a multiple of
// minTexelBufferOffsetAlignment cannot have a view there: a read-only one (storage 0) is given a copy of its bytes as the CPU sees them, at an aligned place in
// this submission's scratch memory, made at each bind and freed with the submission. Final Fantasy Resonance (Unreal Engine 5.6) binds its sprite particles'
// parameters (R32F, 44 elements: colours, sizes) at offsets 36 bytes past a multiple of Adreno's 64, and they read the zero dummy (its battle fires stay missing with
// the copy: another cause). A buffer the GPU writes in the same submission would be read as last copied back; a storage one keeps the dummy (its writes would go to the copy)
typedef struct { uint64_t mem, pool; uint32_t fmt, n; } tbkey;   // pool: the chunk's serial (vkpool_t.serial)
static nvn_hmap g_tbuf_cache = {.klen = sizeof(tbkey)}; static pthread_mutex_t g_tbuf_mu = PTHREAD_MUTEX_INITIALIZER;
// A pool chunk goes (gfx_vk_core.c mtl_pool_del): the views over its buffer leave the cache and are destroyed once the GPU is past the submission open or next (vk_defer_free_bview,
// listed before the buffer itself). Keyed by the serial they were never handed out again (a pool made at the same address has another serial), but never destroyed either: one
// VkBufferView and one entry per buffer texture bound from every pool ever made stayed for the life of the process (a game that makes and drops pools as it streams kept growing)
void vk_tbuf_drop_pool(uint64_t serial) {
    for (int n = 64; n == 64;) {   // 64 keys a pass (nvn_hm_del rehashes), the views destroyed outside the lock
        tbkey ks[64]; VkBufferView vs[64]; n = 0;
        pthread_mutex_lock(&g_tbuf_mu);
        for (uint32_t i = 0; i < g_tbuf_cache.cap && n < 64; i++) {
            if (!g_tbuf_cache.vals[i]) continue;
            memcpy(&ks[n], g_tbuf_cache.keys + (size_t)i * g_tbuf_cache.klen, sizeof ks[n]);
            if (ks[n].pool == serial) n++;
        }
        int nv = 0; for (int j = 0; j < n; j++) { VkBufferView v = nvn_hm_del(&g_tbuf_cache, &ks[j]); if (v) vs[nv++] = v; }
        pthread_mutex_unlock(&g_tbuf_mu);
        for (int j = 0; j < nv; j++) vk_defer_free_bview(vs[j]);
    }
}
VkBufferView vk_tbuf_view(const tex_t *t, int storage) {
    // keyed by the pool too: a pool finalized and another made at the same address has a new VkBuffer, and the old one's memory is freed once the GPU is past it. Keyed by address
    // alone, the view over the old buffer was handed out again and shaders read and wrote freed memory, which the kernel gives to newer buffers (Xenoblade Chronicles 3: the
    // allocator kept inside one of its memory pools had its tree bins overwritten during the opening movie, and malloc crashed at the next scene)
    vkpool_t *pl = t->mem ? vk_pool_of((uint64_t)(uintptr_t)t->mem, 1) : NULL;
    tbkey k = {(uint64_t)(uintptr_t)t->mem, pl ? pl->serial : 0, (uint32_t)t->d.format, t->d.width};
    pthread_mutex_lock(&g_tbuf_mu);
    VkBufferView v = nvn_hm_get(&g_tbuf_cache, &k);
    if (!v) {
        const vkfmt_t *f = vk_fmt(t->d.format); VkBuffer b; VkDeviceSize off = 0;
        uint32_t al = (uint32_t)V.props.limits.minTexelBufferOffsetAlignment;
        int in = f && t->mem && vk_buf_at((uint64_t)(uintptr_t)t->mem, (uint64_t)t->d.width * f->bpb, &b, &off);
        if (in && off % al == 0) {
            VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, NULL, 0, b, f->vk, off, (VkDeviceSize)t->d.width * f->bpb};
            if (vkCreateBufferView(V.dev, &ci, NULL, &v)) v = VK_NULL_HANDLE; else nvn_hm_put(&g_tbuf_cache, &k, v);
        } else if (in && !storage) {
            VkDeviceSize n = (VkDeviceSize)t->d.width * f->bpb, so; VkBuffer sb; void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst);
            uint8_t *p = vk_scratch(n, al, &sb, &so); vk_ubd_read((uint64_t)(uintptr_t)t->mem, n, p);
            VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, NULL, 0, sb, f->vk, so, n};
            if (vkCreateBufferView(V.dev, &ci, NULL, &v)) v = VK_NULL_HANDLE; else vk_defer_free_bview(v);
            static unsigned nc; if (nc++ < 4) VKLOG("buffer texture at a misaligned offset (%llu, not a multiple of %u; format %#x, %u elements): read from a copy", (unsigned long long)off, al, t->d.format, t->d.width);
            pthread_mutex_unlock(&g_tbuf_mu); return v;   // (not cached: a copy of this bind's bytes)
        } else if (in) VKRED_ONCE(16, "storage buffer texture at a misaligned offset: %llu, not a multiple of %u (format %#x, %u elements): zeros", (unsigned long long)off, al, t->d.format, t->d.width);
        else VKRED_ONCE(16, "buffer texture not in a pool (format %#x, %u elements)", t->d.format, t->d.width);
    }
    pthread_mutex_unlock(&g_tbuf_mu);
    return v;
}
// A depth / stencil image read back by the CPU (mtl_read_texels) is copied aspect by aspect: a buffer copy of the depth aspect holds 2 bytes a texel (D16) or 4 (D32F; D24
// in the low 24 bits of 4) and one of the stencil aspect 1, tightly packed, whatever the combined texel's size. The guest's texels (bpb bytes each) are rebuilt from them:
// DEPTH32F_STENCIL8 the float, then the stencil byte, then 3 zero bytes (Maxwell's ZF32_X24S8); DEPTH24_STENCIL8 the depth's low 24 bits with the stencil in the top byte
// (the depth where the copy puts it, as before); STENCIL8 the stencil alone (also where it is kept in a combined image); DEPTH24 kept as D32F (a device without X8_D24
// attachments) back to 24-bit unorm; DEPTH16 and DEPTH32F as copied. Before, the depth aspect alone was copied at the guest's pitch: DEPTH32F_STENCIL8's 8-byte rows over
// 4-byte texels misread every row after the first (the rest stale scratch bytes), and STENCIL8 in a combined image read depth
static void ds_texels(int nvn_format, VkFormat host, const uint8_t *dep, const uint8_t *sten, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) {
        uint32_t d = 0; if (dep) memcpy(&d, dep + (host == VK_FORMAT_D16_UNORM ? 2 : 4) * i, host == VK_FORMAT_D16_UNORM ? 2 : 4);
        uint8_t st = sten ? sten[i] : 0;
        switch (nvn_format) {
        case 0x31: out[i] = st; break;   // STENCIL8
        case 0x32: memcpy(out + 2 * i, &d, 2); break;   // DEPTH16
        case 0x33: if (host == VK_FORMAT_D32_SFLOAT) { float x; memcpy(&x, &d, 4); d = x <= 0 || x != x ? 0 : x >= 1 ? 0xffffffu : (uint32_t)(x * 16777215.0f + 0.5f); }   // DEPTH24
                   d &= 0xffffffu; memcpy(out + 4 * i, &d, 4); break;
        case 0x35: d = (d & 0xffffffu) | (uint32_t)st << 24; memcpy(out + 4 * i, &d, 4); break;   // DEPTH24_STENCIL8
        case 0x36: memcpy(out + 8 * i, &d, 4); out[8 * i + 4] = st; memset(out + 8 * i + 5, 0, 3); break;   // DEPTH32F_STENCIL8
        default: memcpy(out + 4 * i, &d, 4); break;   // DEPTH32F
        }
    }
}
// CPU readback of texels (ReadTexels): the image copied to scratch memory by a submission of its own, waited for
void mtl_read_texels(const tex_t *t, unsigned level, unsigned layer0, const NVNcopyRegion *r, uint8_t *dst, size_t row, size_t img) {
    void mtl_sub_begin(void); uint64_t mtl_sub_commit(void); int mtl_wait(uint64_t, uint64_t);
    mtl_sub_begin();
    vkimg_t *im = vk_tex(t); const vkfmt_t *f = vk_fmt(t->d.format);
    size_t depth = r->depth ? r->depth : 1;
    if (!im || !f) { mtl_sub_commit(); for (size_t z = 0; z < depth; z++) for (int y = 0; y < r->height; y++) memset(dst + z * img + (size_t)y * row, 0, row); return; }
    if (f->dec) { VKRED_ONCE(17, "ReadTexels of a BC texture decoded on the CPU: zeros returned"); mtl_sub_commit(); for (size_t z = 0; z < depth; z++) for (int y = 0; y < (r->height + 3) / 4; y++) memset(dst + z * img + (size_t)y * row, 0, row); return; }
    unsigned bw = f->bw ? f->bw : 1, bh = f->bh ? f->bh : 1;
    size_t pitch = (size_t)((r->width + bw - 1) / bw) * f->bpb, rows = (r->height + bh - 1) / bh;
    int is3d = im->d > 1;
    if (!(im->aspect & VK_IMAGE_ASPECT_COLOR_BIT)) {   // depth / stencil: each aspect copied apart, then the guest's texels (ds_texels above)
        size_t n = (size_t)r->width * rows * depth, db = im->fmt == VK_FORMAT_D16_UNORM ? 2 : 4;
        int want_d = (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && t->d.format != 0x31, want_s = (im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) && (t->d.format == 0x31 || t->d.format == 0x35 || t->d.format == 0x36);
        VkBuffer db_b = VK_NULL_HANDLE, sb_b = VK_NULL_HANDLE; VkDeviceSize db_o = 0, sb_o = 0; uint8_t *dp = NULL, *sp = NULL;
        if (want_d) dp = vk_scratch(n * db, 16, &db_b, &db_o);
        if (want_s) sp = vk_scratch(n, 16, &sb_b, &sb_o);
        VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, im); vk_img_barrier_all(cb);
        for (int a = 0; a < 2; a++) { if (!(a ? sp : dp)) continue;
            VkBufferImageCopy c = {a ? sb_o : db_o, 0, 0, {a ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, level, is3d ? 0 : layer0 + (uint32_t)r->zoffset, is3d ? 1 : (uint32_t)depth},
                                   {r->xoffset, r->yoffset, is3d ? r->zoffset : 0}, {(uint32_t)r->width, (uint32_t)r->height, is3d ? (uint32_t)depth : 1}};
            vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, a ? sb_b : db_b, 1, &c); }
        mtl_wait(mtl_sub_commit(), ~0ull);
        uint8_t *line = malloc(pitch); if (!line) { for (size_t z = 0; z < depth; z++) for (size_t y = 0; y < rows; y++) memset(dst + z * img + y * row, 0, row); return; }
        for (size_t z = 0; z < depth; z++) for (size_t y = 0; y < rows; y++) { size_t k = (z * rows + y) * (size_t)r->width;
            ds_texels(t->d.format, im->fmt, dp ? dp + k * db : NULL, sp ? sp + k : NULL, (size_t)r->width, line); memcpy(dst + z * img + y * row, line, pitch < row ? pitch : row); }
        free(line); return;
    }
    VkBuffer sb; VkDeviceSize so; uint8_t *p = vk_scratch(pitch * rows * depth, 16, &sb, &so);
    VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, im); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {so, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, level, is3d ? 0 : layer0 + (uint32_t)r->zoffset, is3d ? 1 : (uint32_t)depth},
                           {r->xoffset, r->yoffset, is3d ? r->zoffset : 0}, {(uint32_t)r->width, (uint32_t)r->height, is3d ? (uint32_t)depth : 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, sb, 1, &c);
    mtl_wait(mtl_sub_commit(), ~0ull);
    for (size_t z = 0; z < depth; z++) for (size_t y = 0; y < rows; y++) memcpy(dst + z * img + y * row, p + (z * rows + y) * pitch, pitch < row ? pitch : row);
}

// ---------------- texture memory budget (gfx_vk_budget.c): the live images and dropping one ----------------
// Both tables' images into *out (grown as needed); the caller holds g_img_mu (vk_tex calls vk_img_budget_make_room under it)
size_t vk_img_list(vk_img_ref **out, size_t *cap) {
    size_t n = 0;
    for (int m = 0; m < 2; m++) {
        nvn_hmap *h = m ? &g_by_serial : &g_by_key;
        for (uint32_t i = 0; i < h->cap; i++) {
            vkimg_t *im = h->vals[i]; if (!im || im->pins) continue;
            if (n == *cap) { *cap = *cap ? 2 * *cap : 4096; vk_img_ref *nw = realloc(*out, *cap * sizeof **out); if (!nw) return n; *out = nw; }
            (*out)[n++] = (vk_img_ref){h, i, im};
        }
    }
    return n;
}
void vk_img_evict(const vk_img_ref *r) {   // under g_img_mu, from a list taken under the same hold of the lock (a deletion shifts later entries back: the image is looked for again if its slot changed)
    if (r->im->pins) return;
    nvn_hmap *h = r->h; uint32_t i = r->i;
    if (i >= h->cap || h->vals[i] != r->im) { for (i = 0; i < h->cap && h->vals[i] != r->im; i++) {} if (i == h->cap) return; }
    uint8_t key[64]; _Static_assert(sizeof(akey) <= 64, "akey"); memcpy(key, h->keys + (size_t)i * h->klen, h->klen);
    nvn_hm_del(h, key); img_drop(r->im); g_img_evicted++;
}
uint64_t vk_img_vkbytes(void) { return g_img_vkbytes; }

#include "gfx_vk_capture.inc"   // DM_NVN_CAPTURE: frame captures over this backend's registries and images (dm/android/tools/nvn_replay_vk.c replays them)
