"""Exercise the background upscaler warm list independently of the Vulkan driver."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class DeferUpscaler(unittest.TestCase):
    @unittest.skipUnless(host_cc.posix() and host_cc.sanitizers(), "needs POSIX and C sanitizers")
    def test_background_list(self):
        source = (ROOT / "nxnative/dm/android/gfx_vk_exec.c").read_text(encoding="utf-8")
        start = source.index("static int compute_warm_filter_upscalers(")
        function = source[start:source.index("\n}\n", start) + 3]
        code = r"""
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define VKLOG(...) ((void)0)
static pthread_mutex_t g_cmet_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_cmet_loaded, g_cmet, reads;
static void cmet_load(uint64_t *keys, int max) {
    assert(!keys && !max);
    reads++;
    g_cmet_loaded = 1;
}
static int nvn_hm_get(int *map, uint64_t *key) {
    assert(map == &g_cmet && g_cmet_loaded);
    return *key == 4 || *key == 6;
}
FUNCTION
int main(void) {
    uint64_t keys[] = {1, 2, 3, 4, 5, 6};
    unsetenv("DM_VK_DEFER_UPSCALER_WARM");
    unsetenv("DM_VK_UPSCALER_NATIVE");
    assert(compute_warm_filter_upscalers(keys, 6, 2) == 6);
    setenv("DM_VK_DEFER_UPSCALER_WARM", "1", 1);
    assert(compute_warm_filter_upscalers(NULL, -1, 0) == -1);
    assert(compute_warm_filter_upscalers(NULL, 0, 0) == 0);
    assert(compute_warm_filter_upscalers(keys, 6, 6) == 6);
    setenv("DM_VK_UPSCALER_NATIVE", "-1", 1);
    assert(compute_warm_filter_upscalers(keys, 6, 2) == 6);
    setenv("DM_VK_UPSCALER_NATIVE", "2", 1);
    assert(compute_warm_filter_upscalers(keys, 6, 2) == 6);
    assert(!reads);
    setenv("DM_VK_UPSCALER_NATIVE", "0", 1);
    assert(compute_warm_filter_upscalers(keys, 6, 2) == 4);
    assert(keys[0] == 1 && keys[1] == 2 && keys[2] == 4 && keys[3] == 6);
    assert(compute_warm_filter_upscalers(keys, 2, 0) == 0);
    assert(compute_warm_filter_upscalers(keys + 2, 2, 0) == 2);
    assert(reads == 1);
    assert(!pthread_mutex_trylock(&g_cmet_mu));
    pthread_mutex_unlock(&g_cmet_mu);
}
""".replace("FUNCTION", function)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "defer.c"
            exe = path.with_suffix("")
            path.write_text(code, encoding="utf-8")
            subprocess.run(["cc", "-std=gnu11", "-fsanitize=address,undefined",
                            "-pthread", str(path), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
