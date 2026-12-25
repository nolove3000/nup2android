"""Check slow replay accounting with deterministic submission and recorder clocks."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ANDROID = Path(__file__).resolve().parents[1] / 'nxnative/dm/android'


class ReplayProfile(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc'), 'host compiler required')
    def test_complete_windows_and_nested_timers(self):
        core = (ANDROID / 'gfx_vk_core.c').read_text()
        begin = core.index('void mtl_sub_begin(void) {')
        self.assertLess(core.index('vk_prof_begin();', begin), core.index('slot_recycle(s);', begin))
        src = (ANDROID / 'gfx_vk_exec.c').read_text()
        declarations = src[src.index('int g_prof_on;'):src.index('static int g_async_pipe =')]
        start = src[src.index('static uint64_t nested_tex,'):src.index('void vk_exec_reset(void)')]
        end = src[src.index('void vk_prof_end(void) {'):src.index('// Linear render targets (NVN')]
        program = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static struct { uint64_t pipes_built, ns_exec; } g_vkst;
static uint64_t now = 1, g_tex_frame = 2400, drain, g_pkg_n, g_pkg_ns;
static uint64_t tick(void) { return now; }
uint64_t vk_dq_wait_ns(void) { return drain; }
#define VKLOG(...) do { printf(__VA_ARGS__); puts(""); } while (0)
""" + declarations + start + end + r"""
int main(void) {
    vk_prof_begin();
    now += 50000000;
    vk_prof_end();
    if (!g_prof_on) return 0;
    g_tex_frame = 2699;
    vk_prof_begin();
    g_prof3_ns[2] = 2000000;
    g_prof3_ns[3] = 8 << 20;
    g_pkg_ns += 5000000;
    now += 6000000;
    vk_prof_end();
    vk_prof_begin();
    g_prof3_ns[4] = 16 << 20;
    g_pkg_ns += 3000000;
    now += 4000000;
    vk_prof_end();
    g_tex_frame = 2700;
    vk_prof_begin();
    prof_setup = 6000000;
    g_vkst.ns_exec += 42000000;
    g_prof_ns[1] = 20000000;
    g_prof_ns[5] = 24000000;
    nested_tex = 16000000;
    g_prof3_ns[0] = 3000000;
    g_prof3_ns[1] = 4000000;
    drain += 1000000;
    now += 50000000;
    vk_prof_end();
    vk_prof_end();
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / 'test'
            subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-x', 'c',
                            '-', '-o', str(exe)], input=program, text=True, check=True)
            def run(enabled):
                return subprocess.check_output([str(exe)], text=True,
                                               env=dict(os.environ, DM_VK_PROF_SLOW=enabled))

            self.assertEqual(run('0'), '')
            report = run('1')
            self.assertEqual(report.count('scratch window'), 1)
            self.assertIn('2400: allocated 8.0 MiB in 2.00 ms, reused 16.0 MiB, uploads 8.00 ms', report)
            self.assertEqual(report.count('phases:'), 2)
            self.assertIn('setup 6.00 ms, commands 42.00 ms, outside both 2.00 ms', report)
            self.assertIn('estimated remainder 14.00 ms', report)
