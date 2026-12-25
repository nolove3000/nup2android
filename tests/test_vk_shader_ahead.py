"""Exercise the actual decoder queue and NVN key lookup with synthetic bundle entries."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

DM = Path(__file__).resolve().parents[1] / 'nxnative/dm'


@unittest.skipUnless(os.name == 'posix' and shutil.which('cc'), 'POSIX C compiler required')
class ShaderAhead(unittest.TestCase):
    def test_decode_transfer_and_cancellation(self):
        shader = (DM / 'android/gfx_vk_shader.c').read_text()
        nvn = (DM / 'gfx/nvn/hle_nvn.c').read_text()
        start = shader.index('enum { SPV_AHEAD =')
        queue = shader[start:shader.index('// Run-time capture:', start)]
        start = shader.index('static pthread_cond_t ahead_cv')
        queue += shader[start:shader.index('static int set_of(', start)]
        start = nvn.index('int nvn_program_known_keys(')
        lookup = nvn[start:nvn.index('\n}', start) + 2]
        src = r"""
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <stdint.h>
#include <assert.h>
#include <string.h>
typedef struct { uint64_t key; unsigned stage, spv_size; } bent;
static bent entries[256];
static const bent *g_ent = entries;
static const void *g_bundle = entries;
static const unsigned g_nent = 256;
static const bent *find(uint64_t k) { return k && k <= g_nent ? &entries[k-1] : NULL; }
static void bundle_auto(void) {}
static uint32_t *bundle_spv(const bent *e, uint32_t *n) {
    if (e->key == 7) return NULL;
    uint32_t *w = malloc(16);
    assert(w);
    w[0] = e->key;
    *n = 4;
    return w;
}
#define MAGIC(a,b,c,d) 777
typedef struct { uint32_t magic; uint64_t serial; } prog_t;
typedef struct { uint8_t key[6][8]; uint8_t ok; } prog_keys_t;
static prog_keys_t record;
static void *g_pk = &record;
static pthread_mutex_t g_pk_mu = PTHREAD_MUTEX_INITIALIZER;
static const void *CFDictionaryGetValue(void *dict, const void *key) {
    return (uintptr_t)key == 1 ? dict : NULL;
}
""" + lookup + '\n' + queue + r"""
int main(void) {
    for (unsigned i=0; i<g_nent; i++) entries[i] = (bent){i+1, 0, 128};
    uint64_t keys[6];
    record.key[0][7] = 1;
    record.key[1][7] = 2;
    record.key[2][7] = 3;
    record.key[4][0] = 1;
    record.ok = 0x15;
    assert(nvn_program_known_keys(2, keys) == 0);
    assert(nvn_program_known_keys(1, keys) == 3);
    assert(keys[0] == 1 && keys[1] == 3 && keys[2] == (1ull << 56));
    unsetenv("DM_VK_SPV_AHEAD");
    prog_t p = {777, 1};
    mtl_nat_prog(NULL, &p, 1);
    uint32_t n = 0;
    assert(!atomic_load(&ahead_active) && !ahead_take(entries, &n));

    // Drive dequeue and completion separately so cancellation is deterministic.
    static uint8_t seen[256];
    ahead_seen = seen;
    atomic_store(&ahead_active, 1);
    entries[200].spv_size = 0;
    entries[201].spv_size = SPV_AHEAD_BYTES + 1;
    ahead_hint(&entries[200]);
    ahead_hint(&entries[201]);
    assert(!ahead_write);
    entries[2].stage = 1;
    mtl_nat_prog(NULL, &p, 1);
    mtl_nat_prog(NULL, &p, 1);
    assert(ahead_write == 1);
    ahead_decode(&ahead[ahead_read++], entries);
    uint32_t *w = ahead_take(entries, &n);
    assert(n == 4 && w && *w == 1);
    free(w);
    assert(!ahead_take(entries, &n));
    ahead_hint(entries + 1);
    assert(!ahead_take(entries + 1, &n));
    ahead_decode(&ahead[ahead_read++], entries + 1);
    assert(!ahead_take(entries + 1, &n));
    ahead_hint(entries + 6);
    ahead_decode(&ahead[ahead_read++], entries + 6);
    assert(!ahead_take(entries + 6, &n));

    // A slow worker finishes after a full ring wrap. Its result must not
    // displace the newer job that owns the same physical slot.
    for (unsigned i=10; i<10+SPV_AHEAD; i++) ahead_hint(entries + i);
    uint64_t h = ahead_write;
    ahead_hint(entries + 90);
    assert(ahead_write == h);
    ahead_slot *old = &ahead[ahead_read++ % SPV_AHEAD];
    ahead_hint(entries + 90);
    ahead_decode(old, entries + 10);
    assert(!old->words && old->entry == entries + 90);
    ahead_decode(old, entries + 90);
    w = ahead_take(entries + 90, &n);
    assert(w && *w == 91);
    free(w);
}
"""
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / 'check'
            subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-pthread',
                            '-x', 'c', '-', '-o', str(exe)], input=src, text=True, check=True)
            subprocess.run([str(exe)], check=True, timeout=10)
