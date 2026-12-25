"""Exercise contiguous image slots using the Vulkan allocator's real C functions."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests import host_cc


class ImageRuns(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc') and host_cc.sanitizers(), 'requires compiler and sanitizers')
    def test_aligned_runs_and_retirement(self):
        core = (Path(__file__).resolve().parents[1] / 'nxnative/dm/android/gfx_vk_core.c').read_text()

        def section(start, end):
            at = core.index(start)
            return core[at:core.index(end, at)]

        source = (PRELUDE + section('enum { IMG_CLASSES', 'static imgblk *img_block_new') +
                  section('static VkDeviceMemory img_borrow_run', 'static VkDeviceMemory vk_image_memory_') +
                  section('static void img_sub_free(imgsub *s) {', 'void vk_defer_free_buffer') + CHECKS)
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / 'ranges'
            subprocess.run(['cc', '-std=gnu11', '-O1', '-pthread', '-fsanitize=address,undefined',
                            '-fno-sanitize-recover=all', '-x', 'c', '-', '-o', str(exe)],
                           input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True)


PRELUDE = r'''
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
typedef uint64_t VkDeviceSize, VkDeviceMemory;
typedef struct { VkDeviceSize size, alignment; } VkMemoryRequirements;
#define VK_NULL_HANDLE 0
'''

CHECKS = r'''
#define MB (1ull << 20)
static void reject(imgblk *b, uint32_t type, VkDeviceSize size, VkDeviceSize align) {
    uint64_t mask = b->bits[0];
    uint32_t n = b->nfree;
    VkMemoryRequirements req = {size, align};
    VkDeviceSize off = 0;
    void *sub = NULL;
    assert(!img_borrow_run(&req, type, &off, &sub));
    assert(!off && !sub && b->nfree == n && b->bits[0] == mask);
}

int main(void) {
    // Class 14 has 64 slots of 512 KiB. Two live images must never overlap.
    imgblk b = {.m = 17, .type = 2, .cls = 14, .nslot = 64, .nfree = 64, .bits = {UINT64_MAX}};
    g_imgblk[14] = &b;
    reject(&b, 1, 4*MB, 4096);
    reject(&b, 2, 4*MB, 8192);
    reject(&b, 2, 17*MB, 4096);
    void *a = NULL, *c = NULL;
    VkDeviceSize off = 0;
    VkMemoryRequirements req = {6*MB + 4096, 4096};
    assert(img_borrow_run(&req, 2, &off, &a) == 17 && off == 51*MB/2);
    assert(img_borrow_run(&req, 2, &off, &c) == 17 && off == 38*MB/2);
    assert(b.nfree == 38 && b.bits[0] == (1ull << 38)-1);
    img_sub_free(a);
    assert(b.nfree == 51 && !(b.bits[0] & (1ull << 50)));
    img_sub_free(c);
    assert(b.nfree == 64 && b.bits[0] == UINT64_MAX);
    b.bits[0] = 0xaaaaaaaaaaaaaaaaull;
    b.nfree = 32;
    reject(&b, 2, 3*MB, 4096);
    b.bits[0] = (1ull << 21)-1;
    b.nfree = 21;
    reject(&b, 2, 3*MB, 4096);  // would leave only 15 free
    b.bits[0] = (1ull << 22)-1;
    b.nfree = 22;
    req.size = 3*MB;
    assert(img_borrow_run(&req, 2, &off, &a) == 17 && b.nfree == 16);
    img_sub_free(a);
    assert(b.bits[0] == (1ull << 22)-1);
    // Ordinary single slots also exist above the first bitmap word.
    imgblk other = {.nslot = 512};
    imgsub *s = malloc(sizeof *s);
    *s = (imgsub){&other, 511, 1};
    img_sub_free(s);
    assert(other.bits[7] == 1ull << 63 && other.nfree == 1);
    return 0;
}
'''
