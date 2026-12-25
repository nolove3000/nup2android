"""Exercise the renderer's spare selection and capacity accounting on the host."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests import host_cc


class ImageSpares(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc') and host_cc.sanitizers(), 'requires C compiler and sanitizers')
    def test_selection_and_retirement(self):
        source = (Path(__file__).resolve().parents[1] / 'nxnative/dm/android/gfx_vk_core.c').read_text()
        start = source.index('enum { IMG_SPARES_CAP')
        end = source.index('static struct { int state, cls, failed, thread;', start)
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / 'check'
            subprocess.run(['cc', '-std=gnu11', '-O1', '-fsanitize=address,undefined',
                            '-fno-sanitize-recover=all', '-pthread', '-x', 'c', '-', '-o', str(exe)],
                           input=PRELUDE + source[start:end] + CHECKS, text=True, check=True)
            subprocess.run([str(exe)], check=True)


PRELUDE = r'''
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t VkDeviceSize, VkDeviceMemory;
static int fail_growth;
static void *grow(void *ptr, size_t size) { return fail_growth ? NULL : realloc(ptr, size); }
#define realloc grow
#define VK_NULL_HANDLE 0
#define VKLOG(...) ((void)0)
static pthread_mutex_t g_imgblk_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { int dev; } V;
static void vkFreeMemory(int dev, VkDeviceMemory m, void *arg) { assert(m); }
'''

CHECKS = r'''
#define MB (1ull<<20)
static void put(int id, uint64_t size, uint32_t type) {
    VkDeviceMemory freed[IMG_SPARES_CAP+2];
    assert(!spare_put(id,size,type,freed));
}
int main(void) {
    g_spares_n=32; g_spare_cap=96*MB; g_spare_max=40*MB;
    int left=0;
    put(1,7*MB,2); put(2,4*MB,1); put(3,5*MB,2); put(4,4*MB,2);
    // Failure to grow the owner table leaves a padded spare available.
    fail_growth=1;
    assert(!img_spare_take(3*MB,2,0,&left));
    assert(!g_img_own_n && !g_img_padding && g_spare_bytes==20*MB);
    fail_growth=0;
    // Prefer a later exact fit over a larger block. Exclude the wrong type.
    assert(img_spare_take(4*MB,2,0,&left)==4 && g_img_own[g_img_own_n-1].size==4*MB && left);
    assert(!img_spare_take(4*MB,2,1,&left)); // speculative, exact only
    assert(!img_spare_take(8*MB,2,0,&left));
    assert(!img_spare_take(MB,2,0,&left));
    assert(!img_spare_take(4*MB,0,0,&left));
    assert(img_spare_take(4*MB,2,0,&left)==3 && g_img_own[g_img_own_n-1].size==5*MB);
    assert(g_img_padding==MB && g_spare_bytes==11*MB);

    assert(!img_spare_take(5*MB,2,1,&left)); // live
    img_own_free_(3);
    assert(!g_img_padding && g_spare_bytes==16*MB);
    assert(img_spare_take(5*MB,2,1,&left)==3 && g_img_own[g_img_own_n-1].size==5*MB);
    // Retire several padded images out of order. Verify the aggregate limit.
    for (int i=0;i<5;i++) put(10+i,12*MB,3);
    for (int i=0;i<4;i++) {
        VkDeviceMemory m=img_spare_take(6*MB,3,0,&left);
        assert(m && g_img_own[g_img_own_n-1].size==12*MB);
    }
    assert(g_img_padding==24*MB);
    assert(!img_spare_take(6*MB,3,0,&left));
    assert(img_spare_take(12*MB,3,0,&left));
    while(g_img_own_n) img_own_free_(g_img_own[0].m);
    assert(!g_img_padding && g_spare_bytes==80*MB);
    // An untracked allocation from the helper must not consume padding.
    g_spare_cap=128*MB; put(20,41*MB,4);
    assert(!img_spare_take(40*MB,4,0,&left));
    assert(img_spare_take(41*MB,4,0,&left)==20);
    g_spare_cap=4*MB;
    assert(!img_spare_take(2*MB,2,0,&left));
    assert(img_spare_take(6*MB,2,0,&left)==1);
    free(g_img_own);
    return 0;
}
'''
