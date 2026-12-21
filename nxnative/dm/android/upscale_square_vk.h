// Audited spatial upscaler reconstruction (signed-square for OoT; SGSR 1 for linear/encoded Switch 2 NDSR).
// Include after gfx_vk.h so vkimg_t and Vulkan types are declared.
#ifndef DM_UPSCALE_SQUARE_VK_H
#define DM_UPSCALE_SQUARE_VK_H
enum { DM_UPSCALE_BILINEAR = 0, DM_UPSCALE_CUBIC = 1, DM_UPSCALE_SGSR = 2 };
int vk_upscale_square(vkimg_t *src, VkImageView source_view, vkimg_t *dst, VkImageView dst_view, const VkImageBlit *region);
int vk_upscale_sgsr(vkimg_t *src, VkImageView source_view, vkimg_t *dst, VkImageView dst_view, const VkImageBlit *region, int is_linear);
int vk_upscale_square_key(uint64_t key);
int dm_vk_upscaler_available(void);
int dm_vk_upscaler_has_cubic(void);
int dm_vk_upscaler_mode_get(void);
int dm_vk_upscaler_mode_explicit(void);
void dm_vk_upscaler_mode_set(int mode);
int dm_vk_upscaler_sgsr_get(void);
void dm_vk_upscaler_sgsr(int on);
#endif
