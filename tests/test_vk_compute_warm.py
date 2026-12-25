"""Use the whole bundle index for recorded compute keys, including late keys."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class ComputeWarm(unittest.TestCase):
    @unittest.skipUnless(host_cc.posix() and host_cc.sanitizers(), "needs POSIX and C sanitizers")
    def test_recorded_keys(self):
        source = (ROOT / "nxnative/dm/android/gfx_vk_exec.c").read_text(encoding="utf-8")
        start = source.index("static int compute_warm_keys(uint64_t *keys, int max, int *late_from) {")
        function = source[start:source.index("\n}\n", start) + 3]
        code = r"""
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define VKLOG(...) ((void)0)
static pthread_mutex_t g_cmet_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_cw_warmup;
static int count = 5000;
int vk_shader_keys(uint32_t stage, uint64_t *out, int max) {
    assert(stage == 5);
    int n = count < max ? count : max;
    for (int i=0; i<n; i++) out[i] = i + 1;
    return n;
}
int vk_shader_stage(uint64_t key) {
    return key == 5001 ? 6 : key == 5002 ? 7 : key > count ? -1 : 5;
}
static int cmet_load(uint64_t *keys, int max) {
    const uint64_t recorded[] = {5001, 5002, 9000, 7, 5, 5000, 33, 4097};
    assert(max >= 8);
    memcpy(keys, recorded, sizeof recorded);
    return 8;
}
static int skip_listed(uint64_t key) { return key == 7; }
static int upscaler_kernel(uint64_t key) { return key == 5; }
FUNCTION
int main(void) {
    int late = -1;
    uint64_t keys[8] = {0};
    unsetenv("DM_VK_COMPUTE_MET_AHEAD");
    setenv("DM_VK_COMPUTE_WARM_MAX", "2", 1);
    assert(compute_warm_keys(keys, 8, &late) == -1 && late == 0);
    setenv("DM_VK_COMPUTE_MET_AHEAD", "1", 1);
    assert(compute_warm_keys(keys, 8, &late) == 2 && late == 2);
    assert(keys[0] == 5000 && keys[1] == 33 && !keys[2]);
    g_cw_warmup = 1;
    assert(compute_warm_keys(keys, 8, &late) == 3 && late == 3 && keys[2] == 4097);
    assert(compute_warm_keys(keys, 1, &late) == 1 && late == 1 && keys[0] == 5000);
    count = 7;
    setenv("DM_VK_COMPUTE_WARM_MAX", "8", 1);
    assert(compute_warm_keys(keys, 8, &late) == 6 && late == 5 && keys[5] == 5);
}
""".replace("FUNCTION", function)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warm.c"
            exe = path.with_suffix("")
            path.write_text(code, encoding="utf-8")
            subprocess.run(["cc", "-std=gnu11", "-fsanitize=address,undefined",
                            "-pthread", str(path), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
