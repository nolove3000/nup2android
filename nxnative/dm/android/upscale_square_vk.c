// Encoded-RGB spatial reconstruction for an explicitly audited compute upscaler contract.
// Filter in the original encoded domain, then apply signed-square into an RGBA16F intermediate.
// A 1:1 nearest blit converts that result to the guest RGB output, whose native format may lack storage support.
#include "gfx_vk.h"
#include "upscale_square_vk.h"
#include "upscale_square_comp.spv.h"
#include "upscale_sgsr_comp.spv.h"   // DM_VK_UPSCALER_FILTER=sgsr: Snapdragon GSR 1 (BSD-3-Clause, notice in shaders/upscale_sgsr.comp)
#include "upscale_sgsr_linear_comp.spv.h"   // SGSR 1 for linear-HDR and perceptually-encoded Switch 2 NDSR upscalers
#include "upscale_square_vert.spv.h"
#include "upscale_square_frag.spv.h" 
#include "upscale_square_exact_frag.spv.h"   // DM_VK_UPSCALER_EXACT: the direct pass with the compute + blit path's roundings
#include "upscale_sgsr_frag.spv.h"          // direct-to-color-attachment FP16 SGSR 1 fragment pass (modes 0/1/2)
#include <stdatomic.h>
#include <string.h>
#include <stdlib.h>

typedef struct { uint32_t w, h; } square_pc;
typedef struct { uint32_t w, h, ox, oy; float u0, v0, uw, vh; } sgsr_lin_pc;
typedef struct { float u0, v0, uw, vh; } sgsr_gfx_pc;
typedef struct { VkImage img; VkDeviceMemory mem; VkImageView view; uint32_t w, h; } square_image;
typedef struct { VkFormat fmt; uint8_t mode; VkPipeline pipe; int failed; } sgsr_gfx_entry;
static struct {
    VkShaderModule mod[2]; VkSampler sampler; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe[2]; int failed[2]; int cs_layout_ok;
    VkShaderModule lin_mod; VkPipelineLayout lin_pl; VkPipeline lin_pipe[2]; int lin_failed[2];
    VkShaderModule vs, fs; VkDescriptorSetLayout gfx_dsl; VkPipelineLayout gfx_pl; VkPipeline gfx_pipe; int gfx_failed; int gfx_base_ok;
    VkShaderModule xfs; VkPipelineLayout xpl; VkPipeline xpipe; int x_failed;   // the exact fragment pass (upscale_square_exact.frag)
    VkShaderModule sgsr_fs; VkPipelineLayout sgsr_gfx_pl; int sgsr_gfx_init_failed;
    sgsr_gfx_entry sgsr_gfx[12]; int sgsr_gfx_n;
    square_image image;
} g_square;
static _Atomic int g_upscaler_mode = -1;       // -1 unset (follows env), 0 bilinear, 1 cubic, 2 SGSR 1
static _Atomic int g_upscaler_explicit = 0;    // 1 once set live via menu / settings.txt
int dm_vk_upscaler_has_cubic(void) {
    const char *sq = getenv("DM_VK_UPSCALER_SQUARE_CS");
    if (sq && *sq) return 0;
    const char *lin = getenv("DM_VK_UPSCALER_LINEAR_CS");
    return lin && *lin ? 1 : 0;
}
int dm_vk_upscaler_mode_explicit(void) {
    return atomic_load_explicit(&g_upscaler_explicit, memory_order_relaxed);
}
int dm_vk_upscaler_mode_get(void) {
    int v = atomic_load_explicit(&g_upscaler_mode, memory_order_relaxed);
    if (v < 0) {
        const char *flt = getenv("DM_VK_UPSCALER_FILTER");
        if (flt && !strcmp(flt, "sgsr")) v = DM_UPSCALE_SGSR;
        else if (flt && !strcmp(flt, "cubic")) v = DM_UPSCALE_CUBIC;
        else if (flt && !strcmp(flt, "bilinear")) v = DM_UPSCALE_BILINEAR;
        else if (dm_vk_upscaler_has_cubic()) {
            const char *ce = getenv("DM_VK_UPSCALER_CUBIC");
            v = ce && atoi(ce) ? DM_UPSCALE_CUBIC : DM_UPSCALE_BILINEAR;
        } else v = DM_UPSCALE_BILINEAR;
        atomic_store_explicit(&g_upscaler_mode, v, memory_order_relaxed);
    }
    return v;
}
void dm_vk_upscaler_mode_set(int mode) {
    if (mode < DM_UPSCALE_BILINEAR || mode > DM_UPSCALE_SGSR) mode = DM_UPSCALE_BILINEAR;
    if (mode == DM_UPSCALE_CUBIC && !dm_vk_upscaler_has_cubic()) mode = DM_UPSCALE_BILINEAR;
    atomic_store_explicit(&g_upscaler_explicit, 1, memory_order_relaxed);
    static const char *const nm[3] = {"bilinear", "Catmull-Rom cubic", "Snapdragon GSR 1"};
    if (atomic_exchange_explicit(&g_upscaler_mode, mode, memory_order_relaxed) != mode)
        VKLOG("upscaler filter switched live: %s", nm[mode]);
}
int dm_vk_upscaler_sgsr_get(void) {
    return dm_vk_upscaler_mode_get() == DM_UPSCALE_SGSR ? 1 : 0;
}
void dm_vk_upscaler_sgsr(int on) {
    dm_vk_upscaler_mode_set(on ? DM_UPSCALE_SGSR : DM_UPSCALE_BILINEAR);
}
int dm_vk_upscaler_available(void) {
    const char *sq = getenv("DM_VK_UPSCALER_SQUARE_CS");
    if (sq && *sq) return 1;
    const char *cs = getenv("DM_VK_UPSCALER_CS");
    return cs && *cs ? 1 : 0;
}

static VkResult square_gfx_make_ex(VkShaderModule fs, VkPipelineLayout layout, VkFormat cfmt, const VkSpecializationInfo *sp, VkPipeline *out);
static VkResult square_gfx_make(VkShaderModule fs, VkPipelineLayout layout, VkPipeline *out) {
    return square_gfx_make_ex(fs, layout, VK_FORMAT_B10G11R11_UFLOAT_PACK32, NULL, out);
}
static int ensure_gfx_base(void) {
    if (g_square.gfx_base_ok) return 1;
    VkResult r;
    if (!g_square.vs) {
        VkShaderModuleCreateInfo vmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof upscale_square_vert_spv, upscale_square_vert_spv};
        if ((r = vkCreateShaderModule(V.dev, &vmi, NULL, &g_square.vs))) return 0;
    }
    if (!g_square.sampler) {
        VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0.0f};
        if ((r = vkCreateSampler(V.dev, &si, NULL, &g_square.sampler))) return 0;
    }
    if (!g_square.gfx_dsl) {
        VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &b};
        if ((r = vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_square.gfx_dsl))) return 0;
        void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *bindings, uint32_t n);
        vk_dsl_register(g_square.gfx_dsl, &b, 1);
    }
    g_square.gfx_base_ok = 1;
    return 1;
}
static int square_gfx_pipeline(void) {
    if (g_square.gfx_pipe) return 1;
    if (g_square.gfx_failed) return 0;
    g_square.gfx_failed = 1;
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    if (!ensure_gfx_base()) goto fail;
    VkShaderModuleCreateInfo fmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof upscale_square_frag_spv, upscale_square_frag_spv};
    if ((r = vkCreateShaderModule(V.dev, &fmi, NULL, &g_square.fs))) goto fail;
    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_square.gfx_dsl, 0, NULL};
    if ((r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_square.gfx_pl))) goto fail;
    if ((r = square_gfx_make(g_square.fs, g_square.gfx_pl, &g_square.gfx_pipe))) { g_square.gfx_pipe = VK_NULL_HANDLE; goto fail; }
    VKLOG("signed-square upscaler: direct-to-B10G11R11 fragment pass active (DM_VK_UPSCALER_GFX=0 uses compute+blit)");
    g_square.gfx_failed = 0; return 1;
fail:
    VKLOG("signed-square upscaler direct fragment pass unavailable (%d); falling back to compute+blit", r);
    return 0;
}
static VkPipeline sgsr_gfx_pipeline(VkFormat fmt, int mode) {
    uint8_t m = (uint8_t)(mode < 0 ? 0 : (mode > 2 ? 2 : mode));
    for (int i = 0; i < g_square.sgsr_gfx_n; i++) {
        if (g_square.sgsr_gfx[i].fmt == fmt && g_square.sgsr_gfx[i].mode == m)
            return g_square.sgsr_gfx[i].failed ? VK_NULL_HANDLE : g_square.sgsr_gfx[i].pipe;
    }
    if (g_square.sgsr_gfx_init_failed || g_square.sgsr_gfx_n >= 12) return VK_NULL_HANDLE;
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    if (!ensure_gfx_base()) { g_square.sgsr_gfx_init_failed = 1; return VK_NULL_HANDLE; }
    if (!g_square.sgsr_fs) {
        VkShaderModuleCreateInfo fmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof upscale_sgsr_frag_spv, upscale_sgsr_frag_spv};
        if ((r = vkCreateShaderModule(V.dev, &fmi, NULL, &g_square.sgsr_fs))) { g_square.sgsr_gfx_init_failed = 1; return VK_NULL_HANDLE; }
    }
    if (!g_square.sgsr_gfx_pl) {
        VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(sgsr_gfx_pc)};
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_square.gfx_dsl, 1, &pr};
        if ((r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_square.sgsr_gfx_pl))) { g_square.sgsr_gfx_init_failed = 1; return VK_NULL_HANDLE; }
    }
    sgsr_gfx_entry *e = &g_square.sgsr_gfx[g_square.sgsr_gfx_n++];
    e->fmt = fmt; e->mode = m; e->pipe = VK_NULL_HANDLE; e->failed = 1;
    uint32_t mode_val = (uint32_t)m;
    VkSpecializationMapEntry me = {0, 0, sizeof mode_val};
    VkSpecializationInfo sp = {1, &me, sizeof mode_val, &mode_val};
    if ((r = square_gfx_make_ex(g_square.sgsr_fs, g_square.sgsr_gfx_pl, fmt, &sp, &e->pipe))) {
        e->pipe = VK_NULL_HANDLE;
        VKLOG("SGSR 1 direct fragment pass unavailable for fmt=%d mode=%u (%d); falling back to compute", (int)fmt, (unsigned)m, (int)r);
        return VK_NULL_HANDLE;
    }
    e->failed = 0;
    VKLOG("SGSR 1 direct-to-attachment FP16 fragment pass ready (fmt=%d mode=%u)", (int)fmt, (unsigned)m);
    return e->pipe;
}
static int sgsr_gfx_draw(vkimg_t *src, VkImageView source_view, vkimg_t *dst, VkImageView dst_view,
                         int32_t dx0, int32_t dy0, uint32_t ow, uint32_t oh, uint32_t dw, uint32_t dh,
                         float u0, float v0, float uw, float vh, VkPipeline pipe) {
    vk_end_pass_land(); VkCommandBuffer cb = vk_cmd();
    vk_tex_prepare(cb, src); vk_tex_prepare(cb, dst); vk_img_barrier_all(cb);
    VkDescriptorSet set = vk_alloc_set(g_square.gfx_dsl); if (!set) return 0;
    VkDescriptorImageInfo img = {g_square.sampler, source_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img, NULL, NULL};
    vkUpdateDescriptorSets(V.dev, 1, &w, 0, NULL);
    VkAttachmentLoadOp load_op = (dx0 == 0 && dy0 == 0 && ow == dw && oh == dh) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
    VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, dst_view, VK_IMAGE_LAYOUT_GENERAL, 0, VK_NULL_HANDLE, 0, load_op, VK_ATTACHMENT_STORE_OP_STORE, {0}};
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{dx0, dy0}, {ow, oh}}, 1, 0, 1, &ca, NULL, NULL};
    VkViewport vp = {(float)dx0, (float)dy0, (float)ow, (float)oh, 0.0f, 1.0f};
    VkRect2D sc = {{dx0, dy0}, {ow, oh}};
    sgsr_gfx_pc pc = {u0, v0, uw, vh};
    vkCmdBeginRendering(cb, &ri);
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_square.sgsr_gfx_pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_square.sgsr_gfx_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, &pc);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    dst->gpu_w = 1; vk_img_barrier_all(cb);
    return 1;
}
static VkResult square_gfx_make_ex(VkShaderModule fs, VkPipelineLayout layout, VkFormat cfmt, const VkSpecializationInfo *sp, VkPipeline *out) {
    VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &cfmt, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, g_square.vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", sp}};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &ba};
    VkDynamicState ds[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, ds};
    VkGraphicsPipelineCreateInfo pi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rci, 0, 2, st, &vi, &ia, NULL, &vp, &rs, &ms, NULL, &cb, &dy, layout, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, -1};
    VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &pi, NULL, out); vk_pipeline_cache_changed();
    return r;
}
// The exact fragment pass (DM_VK_UPSCALER_EXACT, DM_VK_UPSCALER_CMP): the plain pass's descriptor layout and vertex shader, push constants (w, h, mode)
typedef struct { uint32_t w, h, mode; } square_xpc;
static int square_exact_pipeline(void) {
    if (g_square.xpipe) return 1;
    if (g_square.x_failed || !square_gfx_pipeline()) return 0;
    g_square.x_failed = 1;
    VkShaderModuleCreateInfo fmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof upscale_square_exact_frag_spv, upscale_square_exact_frag_spv};
    VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(square_xpc)};
    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_square.gfx_dsl, 1, &pr};
    VkResult r = vkCreateShaderModule(V.dev, &fmi, NULL, &g_square.xfs);
    if (!r) r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_square.xpl);
    if (!r) r = square_gfx_make(g_square.xfs, g_square.xpl, &g_square.xpipe);
    if (r) { g_square.xpipe = VK_NULL_HANDLE; VKLOG("signed-square upscaler: exact fragment pass unavailable (%d)", r); return 0; }
    g_square.x_failed = 0; return 1;
}

static int square_pipeline(int sgsr) {
    sgsr = sgsr ? 1 : 0;
    if (g_square.pipe[sgsr]) return 1;
    if (g_square.failed[sgsr]) return 0;
    g_square.failed[sgsr] = 1;
    VkResult r;
    if (!g_square.sampler) {
        VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0.0f};
        if ((r = vkCreateSampler(V.dev, &si, NULL, &g_square.sampler))) goto fail;
    }
    if (!g_square.cs_layout_ok) {
        VkDescriptorSetLayoutBinding b[2] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, b};
        if ((r = vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_square.dsl))) goto fail;
        void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *bindings, uint32_t n);
        vk_dsl_register(g_square.dsl, b, 2);
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(square_pc)};
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_square.dsl, 1, &pr};
        if ((r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_square.pl))) goto fail;
        g_square.cs_layout_ok = 1;
    }
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
        sgsr ? sizeof upscale_sgsr_comp_spv : sizeof upscale_square_comp_spv,
        sgsr ? upscale_sgsr_comp_spv : upscale_square_comp_spv};
    VKLOG("signed-square upscaler filter: %s", sgsr ? "Snapdragon GSR 1" : "bilinear");
    if ((r = vkCreateShaderModule(V.dev, &mi, NULL, &g_square.mod[sgsr]))) goto fail;
    VkComputePipelineCreateInfo pi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, g_square.mod[sgsr], "main", NULL},
        g_square.pl, VK_NULL_HANDLE, -1};
    r = vkCreateComputePipelines(V.dev, V.pcache, 1, &pi, NULL, &g_square.pipe[sgsr]); vk_pipeline_cache_changed();   // (gfx_vk_pipeline_cache.inc: a new entry to save; upstream nx2android #213)
    if (r) { g_square.pipe[sgsr] = VK_NULL_HANDLE; goto fail; }
    g_square.failed[sgsr] = 0; return 1;
fail:
    VKRED_ONCE(342, "signed-square upscaler pipeline unavailable (%d); preserving native shader", r);
    return 0;
}
static int square_image_get(VkCommandBuffer cb, uint32_t w, uint32_t h) {
    square_image *old = &g_square.image;
    if (old->img && old->w == w && old->h == h) return 1;
    square_image fresh = {.w = w, .h = h}; VkResult r;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if ((r = vkCreateImage(V.dev, &ci, NULL, &fresh.img))) goto fail;
    VkMemoryRequirements req; vkGetImageMemoryRequirements(V.dev, fresh.img, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
        vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)};
    if ((r = vkAllocateMemory(V.dev, &ai, NULL, &fresh.mem)) || (r = vkBindImageMemory(V.dev, fresh.img, fresh.mem, 0))) goto fail;
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, fresh.img, VK_IMAGE_VIEW_TYPE_2D,
        VK_FORMAT_R16G16B16A16_SFLOAT, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if ((r = vkCreateImageView(V.dev, &vi, NULL, &fresh.view))) goto fail;
    VkImageMemoryBarrier barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_SHADER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        fresh.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &barrier);
    if (old->view) vk_defer_free_view(old->view);
    if (old->img) vk_defer_free_image(old->img, old->mem);
    *old = fresh; return 1;
fail:
    VKRED_ONCE(343, "signed-square upscaler intermediate unavailable (%d); preserving native shader", r);
    if (fresh.view) vkDestroyImageView(V.dev, fresh.view, NULL);
    if (fresh.img) vkDestroyImage(V.dev, fresh.img, NULL);
    if (fresh.mem) vkFreeMemory(V.dev, fresh.mem, NULL);
    return 0;
}
static int square_region(const vkimg_t *im, const VkImageSubresourceLayers *sub, const VkOffset3D offsets[2],
                         uint32_t *w, uint32_t *h) {
    if (!im || !im->img || im->aspect != VK_IMAGE_ASPECT_COLOR_BIT || im->d != 1 || im->samples != 1 ||
        (im->vtype != VK_IMAGE_VIEW_TYPE_2D && im->vtype != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
        sub->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || sub->layerCount != 1 ||
        sub->mipLevel >= im->levels || sub->mipLevel >= 32 || sub->baseArrayLayer >= im->layers) return 0;
    *w = im->w >> sub->mipLevel; if (!*w) *w = 1;
    *h = im->h >> sub->mipLevel; if (!*h) *h = 1;
    return im->w && im->h && *w <= INT32_MAX && *h <= INT32_MAX &&
        offsets[0].x == 0 && offsets[0].y == 0 && offsets[0].z == 0 &&
        offsets[1].x == (int32_t)*w && offsets[1].y == (int32_t)*h && offsets[1].z == 1;
}
// DM_VK_UPSCALER_CMP=<n> (start-up, a test switch): at the n-th upscale that takes the direct fragment pass, the old compute + blit path is run as well on the same
// input into a scratch image of the destination's format, and both results are read back; at the next upscale (after a device wait) they are compared word by
// word and the B10G11R11 channels' largest difference (in units of their own encoding) and the number of differing pixels are logged
enum { CMP_X = 17 };   // the exact pass's modes 0-15 drawn as well, each into its own image (x[m]), compared with compute + blit
static struct { int n, armed, pending, nx; uint32_t w, h; VkImage scratch; VkDeviceMemory smem; VkBuffer buf; VkDeviceMemory bmem; VkImage x[CMP_X]; VkDeviceMemory xm[CMP_X]; VkImageView xv[CMP_X]; } g_cmp = {-1};
static void cmp_report(void) {
    vkDeviceWaitIdle(V.dev); void *m = NULL;
    if (vkMapMemory(V.dev, g_cmp.bmem, 0, VK_WHOLE_SIZE, 0, &m) == VK_SUCCESS) {
        const uint32_t *a = m, *b = (const uint32_t *)m + (size_t)g_cmp.w * g_cmp.h; uint64_t diff = 0; int mr = 0, mg = 0, mb = 0;
        for (size_t i = 0; i < (size_t)g_cmp.w * g_cmp.h; i++) if (a[i] != b[i]) { diff++;
            int dr = abs((int)(a[i] & 0x7ff) - (int)(b[i] & 0x7ff)), dg = abs((int)(a[i] >> 11 & 0x7ff) - (int)(b[i] >> 11 & 0x7ff)), db = abs((int)(a[i] >> 22) - (int)(b[i] >> 22));
            if (dr > mr) mr = dr; if (dg > mg) mg = dg; if (db > mb) mb = db; }
        VKLOG("upscaler compare (DM_VK_UPSCALER_CMP): %ux%u, %llu of %llu pixels differ between the direct fragment pass and compute+blit; largest difference in encoding units R %d G %d B %d",
              g_cmp.w, g_cmp.h, (unsigned long long)diff, (unsigned long long)g_cmp.w * g_cmp.h, mr, mg, mb);
        for (int x = 0; x < g_cmp.nx; x++) {   // the exact pass's modes against compute + blit (b)
            const uint32_t *c = (const uint32_t *)m + (size_t)(2 + x) * g_cmp.w * g_cmp.h; uint64_t d = 0; int xr = 0, xg = 0, xb = 0;
            for (size_t i = 0; i < (size_t)g_cmp.w * g_cmp.h; i++) if (c[i] != b[i]) { d++;
                int dr = abs((int)(c[i] & 0x7ff) - (int)(b[i] & 0x7ff)), dg = abs((int)(c[i] >> 11 & 0x7ff) - (int)(b[i] >> 11 & 0x7ff)), db = abs((int)(c[i] >> 22) - (int)(b[i] >> 22));
                if (dr > xr) xr = dr; if (dg > xg) xg = dg; if (db > xb) xb = db; }
            if (x == 16) VKLOG("upscaler compare (DM_VK_UPSCALER_CMP): exact pass mode 16 (half by packHalf2x16, 11/10-bit by the attachment): %llu pixels differ from compute+blit; largest R %d G %d B %d", (unsigned long long)d, xr, xg, xb);
            else VKLOG("upscaler compare (DM_VK_UPSCALER_CMP): exact pass mode %d (half %s%s, 11/10-bit %s%s): %llu pixels differ from compute+blit; largest R %d G %d B %d",
                  x, x & 1 ? "toward zero" : "to nearest even", x & 4 ? ", denormals flushed" : "", x & 2 ? "toward zero" : "to nearest even", x & 8 ? ", denormals flushed" : "",
                  (unsigned long long)d, xr, xg, xb);
        }
        vkUnmapMemory(V.dev, g_cmp.bmem); }
    vkDestroyBuffer(V.dev, g_cmp.buf, NULL); vkFreeMemory(V.dev, g_cmp.bmem, NULL); vkDestroyImage(V.dev, g_cmp.scratch, NULL); vkFreeMemory(V.dev, g_cmp.smem, NULL);
    for (int x = 0; x < g_cmp.nx; x++) { vkDestroyImageView(V.dev, g_cmp.xv[x], NULL); vkDestroyImage(V.dev, g_cmp.x[x], NULL); vkFreeMemory(V.dev, g_cmp.xm[x], NULL); }
    g_cmp.nx = 0;
    g_cmp.pending = 0;
}
static int cmp_old_path(VkCommandBuffer cb, vkimg_t *dst, const VkImageBlit *region, VkImageView source_view, uint32_t ow, uint32_t oh);
int vk_upscale_square(vkimg_t *src, VkImageView source_view, vkimg_t *dst, VkImageView dst_view, const VkImageBlit *region) {
    uint32_t iw, ih, ow, oh;
    if (!V.dev || !source_view || !region || !square_region(src, &region->srcSubresource, region->srcOffsets, &iw, &ih) ||
        !square_region(dst, &region->dstSubresource, region->dstOffsets, &ow, &oh) || src->img == dst->img ||
        ow < iw || oh < ih || !(src->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) return 0;
    // Initial audited output is floating RGB. Alpha is deliberately ignored, and there is no implicit sRGB encoding or UNORM clamp.
    if ((src->fmt != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && src->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
         src->fmt != VK_FORMAT_R16G16B16A16_SFLOAT) || dst->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32) return 0;
    static VkFormat last_src, last_dst; static int formats_ok, gfx_ok;
    if (last_src != src->fmt || last_dst != dst->fmt) {
        VkFormatProperties a, b, c; last_src = src->fmt; last_dst = dst->fmt;
        vkGetPhysicalDeviceFormatProperties(V.pd, src->fmt, &a);
        vkGetPhysicalDeviceFormatProperties(V.pd, dst->fmt, &b);
        vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_R16G16B16A16_SFLOAT, &c);
        VkFormatFeatureFlags sample = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        VkFormatFeatureFlags intermediate = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
        formats_ok = (a.optimalTilingFeatures & sample) == sample &&
            (b.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) && (c.optimalTilingFeatures & intermediate) == intermediate;
        gfx_ok = (a.optimalTilingFeatures & sample) == sample &&
            (b.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    }
    static int gfx_on = -1;
    if (gfx_on < 0) { const char *e = getenv("DM_VK_UPSCALER_GFX");
        gfx_on = V.has_dynrender && !(e && *e == '0'); }
    int sgsr = dm_vk_upscaler_sgsr_get();
    if (g_cmp.n < 0) { const char *e = getenv("DM_VK_UPSCALER_CMP"); g_cmp.n = e ? atoi(e) : 0; }
    if (g_cmp.pending) cmp_report();
    // DM_VK_UPSCALER_EXACT=<mode 1-16, 32 = mode 0> (start-up): the direct pass with the compute + blit path's roundings done in the shader (upscale_square_exact.frag; mode
    // bits: half rounding toward zero, 11/10-bit rounding toward zero, half denormals flushed, 11/10-bit denormals flushed; 16: half rounding by packHalf2x16 only). 0 (default): the plain direct pass
    static int xmode = -1; if (xmode < 0) { const char *e = getenv("DM_VK_UPSCALER_EXACT"); xmode = e ? atoi(e) & 63 : 0; if (xmode) VKLOG("signed-square upscaler: exact direct pass, mode %d (DM_VK_UPSCALER_EXACT)", xmode); }
    if (sgsr && gfx_on && gfx_ok && dst_view && (dst->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        VkPipeline spipe = sgsr_gfx_pipeline(dst->fmt, 2);
        if (spipe && sgsr_gfx_draw(src, source_view, dst, dst_view, 0, 0, ow, oh, ow, oh, 0.0f, 0.0f, 1.0f, 1.0f, spipe)) return 1;
    }
    if (!sgsr && gfx_on && gfx_ok && dst_view && (dst->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && square_gfx_pipeline() && (!xmode || square_exact_pipeline())) {
        vk_end_pass_land(); VkCommandBuffer cb = vk_cmd();
        vk_tex_prepare(cb, src); vk_tex_prepare(cb, dst); vk_img_barrier_all(cb);
        VkDescriptorSet set = vk_alloc_set(g_square.gfx_dsl); if (!set) return 0;
        VkDescriptorImageInfo img = {g_square.sampler, source_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img, NULL, NULL};
        vkUpdateDescriptorSets(V.dev, 1, &w, 0, NULL);
        VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, dst_view, VK_IMAGE_LAYOUT_GENERAL, 0, VK_NULL_HANDLE, 0, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE, {0}};
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, {ow, oh}}, 1, 0, 1, &ca, NULL, NULL};
        VkViewport vp = {0.0f, 0.0f, (float)ow, (float)oh, 0.0f, 1.0f};
        VkRect2D sc = {{0, 0}, {ow, oh}};
        vkCmdBeginRendering(cb, &ri);
        vkCmdSetViewport(cb, 0, 1, &vp);
        vkCmdSetScissor(cb, 0, 1, &sc);
        if (xmode) { square_xpc xp = {ow, oh, (uint32_t)xmode == 32u ? 0u : (uint32_t)xmode};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_square.xpipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_square.xpl, 0, 1, &set, 0, NULL);
            vkCmdPushConstants(cb, g_square.xpl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof xp, &xp); }
        else { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_square.gfx_pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_square.gfx_pl, 0, 1, &set, 0, NULL); }
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRendering(cb);
        dst->gpu_w = 1; vk_img_barrier_all(cb);
        if (g_cmp.n > 0 && --g_cmp.n == 0 && formats_ok && square_pipeline(0)) {
            // A failed comparison can leave scratch-image transitions after the barrier above.
            if (!cmp_old_path(cb, dst, region, source_view, ow, oh)) vk_img_barrier_all(cb);
        }
        return 1;
    }
    if (!(dst->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return 0;
    if ((ow + 15u) / 16u > V.props.limits.maxComputeWorkGroupCount[0] || (oh + 7u) / 8u > V.props.limits.maxComputeWorkGroupCount[1]) return 0;
    if (!formats_ok || !square_pipeline(sgsr)) return 0;
    vk_end_pass_land(); VkCommandBuffer cb = vk_cmd();
    vk_tex_prepare(cb, src); vk_tex_prepare(cb, dst); vk_img_barrier_all(cb);
    if (!square_image_get(cb, ow, oh)) return 0;
    // Completion-owned descriptor sets: never rewrite a set still referenced by queued dispatches.
    VkDescriptorSet set = vk_alloc_set(g_square.dsl); if (!set) return 0;
    VkDescriptorImageInfo images[2] = {
        {g_square.sampler, source_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, g_square.image.view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet ws[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[0], NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[1], NULL, NULL}};
    vkUpdateDescriptorSets(V.dev, 2, ws, 0, NULL);
    square_pc pc = {ow, oh};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_square.pipe[sgsr]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_square.pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_square.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (ow + 15) / 16, (oh + 7) / 8, 1);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    VkImageBlit bl = *region;
    bl.srcSubresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bl.srcOffsets[1] = (VkOffset3D){(int32_t)ow, (int32_t)oh, 1};
    vkCmdBlitImage(cb, g_square.image.img, VK_IMAGE_LAYOUT_GENERAL, dst->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    dst->gpu_w = 1; vk_img_barrier_all(cb); return 1;
}

// Explicit shader color metadata; selecting a key in the ordinary upscaler list alone does not infer its transfer.
static uint64_t g_square_keys[64]; static int g_square_count = -1;
static int sgsr_linear_pipeline(int mode) {
    int m = mode ? 1 : 0;
    if (g_square.lin_pipe[m]) return 1;
    if (g_square.lin_failed[m]) return 0;
    g_square.lin_failed[m] = 1;
    VkResult r;
    if (!g_square.sampler) {
        VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0.0f};
        if ((r = vkCreateSampler(V.dev, &si, NULL, &g_square.sampler))) goto fail;
    }
    if (!g_square.cs_layout_ok) {
        VkDescriptorSetLayoutBinding b[2] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, b};
        if ((r = vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_square.dsl))) goto fail;
        void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *bindings, uint32_t n);
        vk_dsl_register(g_square.dsl, b, 2);
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(square_pc)};
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_square.dsl, 1, &pr};
        if ((r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_square.pl))) goto fail;
        g_square.cs_layout_ok = 1;
    }
    if (!g_square.lin_pl) {
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sgsr_lin_pc)};
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_square.dsl, 1, &pr};
        if ((r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_square.lin_pl))) goto fail;
    }
    if (!g_square.lin_mod) {
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof upscale_sgsr_linear_comp_spv, upscale_sgsr_linear_comp_spv};
        if ((r = vkCreateShaderModule(V.dev, &mi, NULL, &g_square.lin_mod))) goto fail;
    }
    uint32_t mode_val = (uint32_t)m;
    VkSpecializationMapEntry me = {0, 0, sizeof mode_val};
    VkSpecializationInfo sp = {1, &me, sizeof mode_val, &mode_val};
    VkComputePipelineCreateInfo pi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, g_square.lin_mod, "main", &sp}, g_square.lin_pl, VK_NULL_HANDLE, -1};
    if ((r = vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &pi, NULL, &g_square.lin_pipe[m]))) goto fail;
    g_square.lin_failed[m] = 0;
    VKLOG("general NDSR upscaler filter: Snapdragon GSR 1 FP16 pipeline ready (mode=%d)", m);
    return 1;
fail:
    VKLOG("general NDSR SGSR 1 upscaler: pipeline setup failed (VkResult %d); falling back to blit", (int)r);
    return 0;
}

int vk_upscale_sgsr(vkimg_t *src, VkImageView source_view, vkimg_t *dst, VkImageView dst_view, const VkImageBlit *region, int is_linear) {
    if (!src || !dst || !region || !source_view || src == dst) return 0;
    if (src->samples != 1 || dst->samples != 1) return 0;
    if (!(src->usage & VK_IMAGE_USAGE_SAMPLED_BIT) || !(dst->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return 0;
    if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    if (region->srcSubresource.layerCount != 1 || region->dstSubresource.layerCount != 1) return 0;
    if (region->srcSubresource.mipLevel >= 32u || region->dstSubresource.mipLevel >= 32u) return 0;
    int32_t sx0 = region->srcOffsets[0].x, sy0 = region->srcOffsets[0].y, sx1 = region->srcOffsets[1].x, sy1 = region->srcOffsets[1].y;
    int32_t dx0 = region->dstOffsets[0].x, dy0 = region->dstOffsets[0].y, dx1 = region->dstOffsets[1].x, dy1 = region->dstOffsets[1].y;
    if (sx0 < 0 || sy0 < 0 || sx1 <= sx0 || sy1 <= sy0 || dx0 < 0 || dy0 < 0 || dx1 <= dx0 || dy1 <= dy0) return 0;
    uint32_t iw = src->w >> region->srcSubresource.mipLevel; if (!iw) iw = 1;
    uint32_t ih = src->h >> region->srcSubresource.mipLevel; if (!ih) ih = 1;
    if ((uint32_t)sx1 > iw || (uint32_t)sy1 > ih) return 0;
    uint32_t ow = (uint32_t)(dx1 - dx0), oh = (uint32_t)(dy1 - dy0);
    if ((ow + 15u) / 16u > V.props.limits.maxComputeWorkGroupCount[0] || (oh + 7u) / 8u > V.props.limits.maxComputeWorkGroupCount[1]) return 0;
    static VkFormat last_in, last_out; static int formats_ok, gfx_ok;
    if (last_in != src->fmt || last_out != dst->fmt) {
        VkFormatProperties a, b, c;
        last_in = src->fmt; last_out = dst->fmt;
        vkGetPhysicalDeviceFormatProperties(V.pd, last_in, &a);
        vkGetPhysicalDeviceFormatProperties(V.pd, last_out, &b);
        vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_R16G16B16A16_SFLOAT, &c);
        VkFormatFeatureFlags sample = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        VkFormatFeatureFlags intermediate = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
        formats_ok = (a.optimalTilingFeatures & sample) == sample &&
            (b.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) && (c.optimalTilingFeatures & intermediate) == intermediate;
        gfx_ok = (a.optimalTilingFeatures & sample) == sample &&
            (b.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    }
    int mode = is_linear ? 0 : 1;
    static int gfx_on = -1;
    if (gfx_on < 0) { const char *e = getenv("DM_VK_UPSCALER_GFX"); gfx_on = V.has_dynrender && !(e && *e == '0'); }
    if (gfx_on && gfx_ok && dst_view != VK_NULL_HANDLE && (dst->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        uint32_t dw = dst->w >> region->dstSubresource.mipLevel; if (!dw) dw = 1;
        uint32_t dh = dst->h >> region->dstSubresource.mipLevel; if (!dh) dh = 1;
        VkPipeline spipe = sgsr_gfx_pipeline(dst->fmt, mode);
        if (spipe && sgsr_gfx_draw(src, source_view, dst, dst_view, dx0, dy0, ow, oh, dw, dh,
                (float)sx0 / (float)iw, (float)sy0 / (float)ih, (float)(sx1 - sx0) / (float)iw, (float)(sy1 - sy0) / (float)ih, spipe))
            return 1;
    }
    if (!formats_ok || !sgsr_linear_pipeline(mode)) return 0;
    int direct = (dst_view != VK_NULL_HANDLE && !(dst->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
                  dst->fmt == VK_FORMAT_R16G16B16A16_SFLOAT && (dst->usage & VK_IMAGE_USAGE_STORAGE_BIT));
    vk_end_pass_land(); VkCommandBuffer cb = vk_cmd();
    vk_tex_prepare(cb, src); vk_tex_prepare(cb, dst); vk_img_barrier_all(cb);
    if (!direct && !square_image_get(cb, ow, oh)) return 0;
    VkDescriptorSet set = vk_alloc_set(g_square.dsl); if (!set) return 0;
    VkDescriptorImageInfo images[2] = {
        {g_square.sampler, source_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, direct ? dst_view : g_square.image.view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet ws[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[0], NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[1], NULL, NULL}};
    vkUpdateDescriptorSets(V.dev, 2, ws, 0, NULL);
    sgsr_lin_pc pc = {ow, oh, direct ? (uint32_t)dx0 : 0u, direct ? (uint32_t)dy0 : 0u,
        (float)sx0 / (float)iw, (float)sy0 / (float)ih, (float)(sx1 - sx0) / (float)iw, (float)(sy1 - sy0) / (float)ih};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_square.lin_pipe[mode]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_square.lin_pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_square.lin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (ow + 15u) / 16u, (oh + 7u) / 8u, 1);
    if (!direct) {
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        VkImageBlit copy_bl = {
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)ow, (int32_t)oh, 1}},
            region->dstSubresource, {region->dstOffsets[0], region->dstOffsets[1]}};
        vkCmdBlitImage(cb, g_square.image.img, VK_IMAGE_LAYOUT_GENERAL, dst->img, VK_IMAGE_LAYOUT_GENERAL, 1, &copy_bl, VK_FILTER_NEAREST);
    }
    dst->gpu_w = 1; vk_img_barrier_all(cb);
    return 1;
}

int vk_upscale_square_key(uint64_t key) {
    if (g_square_count < 0) {
        g_square_count = 0; const char *p = getenv("DM_VK_UPSCALER_SQUARE_CS");
        while (p && *p) {
            uint64_t value = 0; int i;
            if (g_square_count == 64) { g_square_count = 0; break; }
            for (i = 0; i < 16; i++) {
                unsigned char c = (unsigned char)p[i]; unsigned digit;
                if (c >= '0' && c <= '9') digit = c - '0';
                else if (c >= 'a' && c <= 'f') digit = c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') digit = c - 'A' + 10;
                else break;
                value = (value << 4) | digit;
            }
            if (i != 16 || (p[16] && p[16] != ',') || (p[16] == ',' && !p[17])) { g_square_count = 0; break; }
            g_square_keys[g_square_count++] = value; p += 16; if (*p == ',') p++;
        }
        if (g_square_count) VKLOG("upscaler network: %d audited signed-square variants (DM_VK_UPSCALER_SQUARE_CS)", g_square_count);
    }
    for (int i = 0; i < g_square_count; i++) if (g_square_keys[i] == key) return 1;
    return 0;
}

// (DM_VK_UPSCALER_CMP) the old path into a scratch B10G11R11 image, then the destination and the scratch copied to a host-visible buffer, in this command buffer
static int cmp_old_path(VkCommandBuffer cb, vkimg_t *dst, const VkImageBlit *region, VkImageView source_view, uint32_t ow, uint32_t oh) {
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_B10G11R11_UFLOAT_PACK32, {ow, oh, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if (vkCreateImage(V.dev, &ci, NULL, &g_cmp.scratch)) return 0;
    VkMemoryRequirements rq; vkGetImageMemoryRequirements(V.dev, g_cmp.scratch, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)};
    if (vkAllocateMemory(V.dev, &ai, NULL, &g_cmp.smem) || vkBindImageMemory(V.dev, g_cmp.scratch, g_cmp.smem, 0)) return 0;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)ow * oh * 4 * (2 + CMP_X), VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    if (vkCreateBuffer(V.dev, &bi, NULL, &g_cmp.buf)) return 0;
    VkMemoryRequirements br; vkGetBufferMemoryRequirements(V.dev, g_cmp.buf, &br);
    VkMemoryAllocateInfo bai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, br.size, vk_mem_type(br.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
    if (vkAllocateMemory(V.dev, &bai, NULL, &g_cmp.bmem) || vkBindBufferMemory(V.dev, g_cmp.buf, g_cmp.bmem, 0)) return 0;
    VkImageMemoryBarrier ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        g_cmp.scratch, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &ib);
    if (!square_image_get(cb, ow, oh)) return 0;
    VkDescriptorSet set = vk_alloc_set(g_square.dsl); if (!set) return 0;
    VkDescriptorImageInfo images[2] = {{g_square.sampler, source_view, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, g_square.image.view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet ws[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[0], NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[1], NULL, NULL}};
    vkUpdateDescriptorSets(V.dev, 2, ws, 0, NULL);
    square_pc pc = {ow, oh};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_square.pipe[0]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_square.pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_square.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (ow + 15) / 16, (oh + 7) / 8, 1);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)ow, (int32_t)oh, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)ow, (int32_t)oh, 1}}};
    vkCmdBlitImage(cb, g_square.image.img, VK_IMAGE_LAYOUT_GENERAL, g_cmp.scratch, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    VkBufferImageCopy c0 = {0, 0, 0, region->dstSubresource, {0, 0, 0}, {ow, oh, 1}}, c1 = {(VkDeviceSize)ow * oh * 4, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {ow, oh, 1}};
    vkCmdCopyImageToBuffer(cb, dst->img, VK_IMAGE_LAYOUT_GENERAL, g_cmp.buf, 1, &c0);
    vkCmdCopyImageToBuffer(cb, g_cmp.scratch, VK_IMAGE_LAYOUT_GENERAL, g_cmp.buf, 1, &c1);
    for (int x = 0; x < CMP_X && square_exact_pipeline(); x++) {   // each mode of the exact pass into its own image, then into the buffer after the two above
        VkImageCreateInfo xi = ci; xi.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateImage(V.dev, &xi, NULL, &g_cmp.x[x])) break;
        VkMemoryRequirements xr; vkGetImageMemoryRequirements(V.dev, g_cmp.x[x], &xr);
        VkMemoryAllocateInfo xa = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, xr.size, vk_mem_type(xr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)};
        if (vkAllocateMemory(V.dev, &xa, NULL, &g_cmp.xm[x])) { vkDestroyImage(V.dev, g_cmp.x[x], NULL); break; }
        vkBindImageMemory(V.dev, g_cmp.x[x], g_cmp.xm[x], 0);
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_cmp.x[x], VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B10G11R11_UFLOAT_PACK32, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(V.dev, &vi, NULL, &g_cmp.xv[x])) { vkFreeMemory(V.dev, g_cmp.xm[x], NULL); vkDestroyImage(V.dev, g_cmp.x[x], NULL); break; }
        g_cmp.nx = x + 1;
        VkImageMemoryBarrier xb = ib; xb.image = g_cmp.x[x]; xb.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1, &xb);
        VkDescriptorSet xs = vk_alloc_set(g_square.gfx_dsl); if (!xs) break;
        VkDescriptorImageInfo xii = {g_square.sampler, source_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet xw = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, xs, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &xii, NULL, NULL};
        vkUpdateDescriptorSets(V.dev, 1, &xw, 0, NULL);
        VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, g_cmp.xv[x], VK_IMAGE_LAYOUT_GENERAL, 0, VK_NULL_HANDLE, 0, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE, {0}};
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, {ow, oh}}, 1, 0, 1, &ca, NULL, NULL};
        VkViewport vp = {0.0f, 0.0f, (float)ow, (float)oh, 0.0f, 1.0f}; VkRect2D sc = {{0, 0}, {ow, oh}};
        square_xpc xp = {ow, oh, (uint32_t)x};
        vkCmdBeginRendering(cb, &ri); vkCmdSetViewport(cb, 0, 1, &vp); vkCmdSetScissor(cb, 0, 1, &sc);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_square.xpipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_square.xpl, 0, 1, &xs, 0, NULL);
        vkCmdPushConstants(cb, g_square.xpl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof xp, &xp);
        vkCmdDraw(cb, 3, 1, 0, 0); vkCmdEndRendering(cb);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        VkBufferImageCopy cx = {(VkDeviceSize)ow * oh * 4 * (2 + x), 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {ow, oh, 1}};
        vkCmdCopyImageToBuffer(cb, g_cmp.x[x], VK_IMAGE_LAYOUT_GENERAL, g_cmp.buf, 1, &cx);
    }
    vk_img_barrier_all(cb);
    g_cmp.w = ow; g_cmp.h = oh; g_cmp.pending = 1;
    VKLOG("upscaler compare (DM_VK_UPSCALER_CMP): both paths recorded for %ux%u", ow, oh);
    return 1;
}
