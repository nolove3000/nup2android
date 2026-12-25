"""Check the fast-draw state shortcut against a fresh comparison after each bind."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

DM = Path(__file__).resolve().parents[1] / 'nxnative/dm'


@unittest.skipUnless(shutil.which('cc'), 'host compiler required')
class DrawState(unittest.TestCase):
    def test_static_ranges(self):
        src = (DM / 'android/gfx_vk_exec.c').read_text()
        obj = (DM / 'gfx/nvn/nvn_obj.h').read_text()
        start = obj.index('enum {\n    OP_END,')
        ops = obj[start:obj.index('\n};', start) + 3]
        helpers = src[src.index('static int g_fd_static_clean;'):src.index('static int fd_same(')]
        same = src[src.index('static int fd_same('):src.index('#include "gfx_vk_fast_storage.inc"')]
        # Drop only the periodic logging and its dependencies.
        same = same[:same.index('    g_fd_n[w]++;')] + same[same.index('    // Storage can differ'):]
        walk = src[src.index('static void exec_ops(const uint8_t *p, const uint8_t *end) {'):]
        clear = next(line for line in walk.splitlines() if 'fd_preserves_static(' in line)
        self.assertLess(walk.index('g_fd_static_clean = 0;'), walk.index('for (;;)'))
        self.assertLess(walk.index(clear), walk.index('switch (h.op)'))
        code = r'''
#include <assert.h>
#include <stdint.h>
#include <string.h>
static struct {
    int ok, reads_ssbo, prim, indexed, binst, gen, epoch, sub_pass, p, prog_ok;
    unsigned pool;
    const void *prog;
    uint64_t sh[6], bind_sig[6], ssbo[3][16], ssbo_gen, stage_gen[3], push_gen;
    unsigned char a[288], b[416];
    int tbl, poolmask, handle_table;
} g_fd;
static struct {
    int pass_open, bound_pipe, prog_ok;
    const void *prog;
    uint64_t sh[6], bind_sig[6], ssbo[3][16];
    unsigned char blend[288], vp[416];
} S;
static struct { int gen; } g_bc;
static int g_bc_stale, g_tracing, g_draw_binst, g_cmd_gen, g_set_epoch, g_sub_pass, g_fast_storage;
static uint64_t g_ssbo_gen[3], g_memo_push;
static unsigned g_table_attempts, g_table_admitted, g_table_refused[2];
enum table_reuse_reason { TFR_OK };
static enum table_reuse_reason fd_table_reuse_reason(void) { return TFR_OK; }
uint32_t vk_pool_gen(void) { return 0; }
''' + ops + helpers + same + r'''
static void consume(unsigned op) {
''' + clear.replace('h.op', 'op') + r'''
}
int main(void) {
    S.pass_open = g_fd.ok = g_fd.reads_ssbo = g_fast_storage = 1;
    assert(fd_same(0,0,0) == 1 && g_fd_static_clean);
    for (unsigned i=0; i<=OP_COUNT_; ++i) {
        g_fd_static_clean = 1;
        consume(i);
        int keep = i==OP_DRAW || i==OP_DRAW_IDX || i==OP_BIND_UBO || i==OP_BIND_UBO_SMALL ||
                   i==OP_BIND_VBUF || i==OP_BIND_VBUF1 || i==OP_BIND_SSBO;
        assert(!!g_fd_static_clean == keep);
    }
    for (int storage=0; storage<2; ++storage) {
        S.ssbo[0][0] = storage; ++g_ssbo_gen[0];
        for (int k=0; k<704; ++k) {
            unsigned char *b = k<288 ? &S.blend[k] : &S.vp[k-288];
            consume(k<288 ? OP_BIND_STATE : OP_SCISSOR);
            *b = 1; assert(!fd_same(0,0,0));
            *b = 0; assert(fd_same(0,0,0) == 1+storage);
            consume(OP_BIND_VBUF1);
            g_memo_push++; assert(!fd_same(0,0,0)); g_memo_push--;
            S.bind_sig[0]++; assert(!fd_same(0,0,0)); S.bind_sig[0]--;
        }
    }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'check'
            subprocess.run(['cc', '-std=c11', '-O2', '-x', 'c', '-', '-o', exe],
                           input=code, text=True, check=True)
            subprocess.run([exe], check=True, timeout=10)
