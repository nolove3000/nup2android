"""Exercise the Vulkan pass counters with reordered and intermittent passes."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

CORE = Path(__file__).resolve().parents[1] / "nxnative/dm/android/gfx_vk_core.c"


@unittest.skipUnless(shutil.which("cc"), "host C compiler required")
class PassCost(unittest.TestCase):
    def test_timestamp_attribution(self):
        src = CORE.read_text(encoding="utf-8")
        counters = src[src.index("enum { PASS_BUCKETS"):src.index("static int pass_times_on(")]
        meta = next(line for line in src.splitlines() if "} pass_meta;" in line)
        code = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#define VKLOG(...) do { printf(__VA_ARGS__); puts(""); } while (0)
enum { PT_DISPATCH = 0xd15 };
""" + meta + "\n" + counters + r"""
int main(void) {
    pass_meta a = {.key=5, .fmt=PT_DISPATCH, .w=2};
    pass_meta b = {.key=5+PASS_BUCKETS, .fmt=PT_DISPATCH};
    pass_meta g = {.key=5, .w=640, .h=360, .draws=9 | (320u<<16), .fmt=37};
    pass_cost_window(0);
    pass_meta m[] = {{.part=0},{.part=0},{.part=1,.flags=128},
                     {.part=2,.flags=128,.fmt=PT_DISPATCH},{.part=2},
                     {.part=3},{.part=3},{.part=2}};
    uint64_t ticks[] = {1,3, 7,9, 15,17, 25,28, 27,29, 30,30, 33,36, 37,40};
    pass_cost_gaps(m, ticks, 0, 0.25);
    pass_cost_gaps(m, ticks, 1, 0.25);
    pass_cost_gaps(m, ticks, 8, 0.25);
    assert(g_pass_cost.gap_ms[0]==1 && g_pass_cost.gap_pairs[0]==2);
    assert(g_pass_cost.gap_ms[1]==2 && g_pass_cost.gap_pairs[1]==1);
    assert(g_pass_cost.gap_ms[2]==1.5 && g_pass_cost.gap_pairs[2]==1);
    assert(g_pass_cost.gap_overlap==1 && g_pass_cost.gap_invalid==3);
    pass_cost_add(&a, 0.5); pass_cost_add(&b, 1.0); pass_cost_add(&g, 2.0);
    pass_cost_window(0);
    /* Same pass indices in a different order, a hash collision, and a
       second dispatch of the same shader at a different grid size. */
    a.w = 9;
    pass_cost_add(&b, 0.5); pass_cost_add(&a, 0.25); pass_cost_add(&a, 0.25);
    g.flags = 128; pass_cost_add(&g, 0.25);
    g.w = 1280; pass_cost_add(&g, 0.5);
    assert(g_pass_cost.overflow == 0);
    g_pass_present_count = 2;
    pass_cost_window(g_pass_present_count);
    pass_cost_window(2);
    pass_cost_window(1);
    assert(!g_pass_cost.ms[0] && !g_pass_cost.ms[1]);
    assert(!g_pass_cost.gap_pairs[0] && !g_pass_cost.gap_ms[2] && !g_pass_cost.gap_invalid);
    for (unsigned i = 0; i <= PASS_BUCKETS; ++i) {
        a.key = i; pass_cost_add(&a, 0.5);
    }
    assert(g_pass_cost.overflow == 0.5);
    assert(g_pass_cost.ms[1] == (PASS_BUCKETS + 1) * 0.5);
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "pass_cost"
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c",
                            "-", "-o", str(exe)], input=code, text=True, check=True)
            out = subprocess.check_output([str(exe)], text=True)
        self.assertIn("2 frames, 1.375 ms graphics, 1.250 ms compute", out)
        self.assertIn("cs 0000000000000005: 0.5000 ms/frame, 1.50 calls/frame", out)
        self.assertIn("cs 0000000000000405: 0.7500 ms/frame, 1.00 calls/frame", out)
        self.assertIn("0.500 ms within parts (1.00 pairs/frame), 1.000 ms across parts (0.50), 0.750 ms into split passes (0.50)", out)
        self.assertEqual(out.count("last fs 0000000000000005:"), 3)
        self.assertIn("1.0000 ms/frame, 0.50 passes/frame, 4.50 draws/frame", out)

    def test_draw_group_changes(self):
        src = CORE.with_name("gfx_vk_exec.c").read_text(encoding="utf-8")
        defs = src[src.index("enum { TSG_MAX ="):src.index("static void tsg_init(")]
        hook = src[src.index("void vk_tsg_draw(void) {"):src.index("void vk_tsg_end(void) {")]
        code = r"""
#include <stdint.h>
#include <assert.h>
typedef void *VkQueryPool;
typedef struct { uint64_t key; } shader;
static struct { shader *sh[2]; } S;
""" + defs + r"""
static void tsg_ts(int kind) {
    assert(kind == 1);
    if (g_tsg.nts >= TSG_MAX) return;
    int i = g_tsg.nts++;
    g_tsg.vs[i] = S.sh[0] ? S.sh[0]->key : 0;
    g_tsg.fs[i] = S.sh[1] ? S.sh[1]->key : 0;
}
""" + hook + r"""
int main(void) {
    shader v = {1}, f = {2}, alt = {3};
    S.sh[0] = &v; S.sh[1] = &f;
    vk_tsg_draw(); assert(!g_tsg.nts);
    g_tsg.active = 1; g_tsg.n = 3;
    vk_tsg_draw(); vk_tsg_draw(); vk_tsg_draw();
    assert(g_tsg.nts == 1 && !g_tsg.mixed[0]);
    vk_tsg_draw(); S.sh[0] = &alt; vk_tsg_draw(); S.sh[0] = &v; vk_tsg_draw();
    assert(g_tsg.mixed[1]);
    vk_tsg_draw(); S.sh[1] = 0; vk_tsg_draw(); vk_tsg_draw();
    assert(g_tsg.mixed[2]);
    vk_tsg_draw(); vk_tsg_draw(); assert(!g_tsg.mixed[3]);
    g_tsg.nts = TSG_MAX; vk_tsg_draw(); vk_tsg_draw();
    assert(g_tsg.nts == TSG_MAX);
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "draw_group"
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c",
                            "-", "-o", str(exe)], input=code, text=True, check=True)
            subprocess.run([str(exe)], check=True)
