#!/usr/bin/env python3
"""Actual sampler snapshot lookup/cache regression; no GPU or flower attribution."""
from pathlib import Path
import hashlib
import json
import os
import resource
import subprocess

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "dist/native-host-test"
EXEC = ROOT / "nxnative/dm/android/gfx_vk_exec.c"
TEX = ROOT / "nxnative/dm/android/gfx_vk_tex.c"

def function(src, decl):
    start = src.index(decl)
    pos = src.index("{", start) + 1
    depth = 1
    while depth:
        depth += (src[pos] == "{") - (src[pos] == "}")
        pos += 1
    return src[start:pos]

ex, tx = EXEC.read_text(), TEX.read_text()
start = tx.index("uint64_t g_samp_gen =")
decl = tx[start:tx.index("uint64_t mtl_samp_seq(void)", start)]
jobdecl = next(line for line in tx.splitlines() if line.startswith("static struct { uint64_t id, refs, sampler_seq, texture_seq; } *g_registry_jobs;"))
actual = "\n".join(function(tx, d) for d in (
    "static int registry_job_sampler_seq(",
    "void mtl_reg_samp(",
    "static const samp_par *samp_at(int sid, uint64_t seq) {",
    "static const samp_par *samp_job_at(int sid) {",
    "VkSampler vk_samp_by_id(",
    "VkSampler vk_samp_at(int sid, uint64_t seq, int nearest) {",
))
cache = function(ex, "static VkSampler samp_cached(")
prefix = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nvn_obj.h"
#include "nvn_hmap.h"
typedef void *VkSampler;
#define VK_NULL_HANDLE NULL
#define LOG(...) ((void)0)
#define die(...) abort()
static uint64_t current_job, g_set_epoch = 1;
static int logical;
int nvn_logical_queues_on(void) { return logical; }
uint64_t nvn_replaying_job(void) { return current_job; }
static pthread_mutex_t g_rmu = PTHREAD_MUTEX_INITIALIZER;
static int g_registry_logical = 1, g_sid_max;
static size_t g_registry_njobs;
static volatile int g_vk_samp_log;
static nvn_hmap g_samp_cache = {.klen = sizeof(samp_par)};
static VkSampler make_sampler(const samp_par *p) {
    /* Only native handle creation is modeled. Distinct tested LOD identities. */
    return (VkSampler)(uintptr_t)((uint64_t)p->lod_min + 1);
}
"""
suffix = r"""
static unsigned checks, native_lookups;
static VkSampler counted_lookup(int sid) {
    native_lookups++;
    return vk_samp_by_id(sid);
}
#define vk_samp_by_id counted_lookup
CACHE
#undef vk_samp_by_id

static void reg(int sid, unsigned value) {
    samp_par p = {0};
    p.lod_min = p.lod_max = (float)value;
    p.magf = p.minf = 1;
    mtl_reg_samp(sid, &p);
}
static void retain(uint64_t id) {
    /* Job publication/lifetime is covered by test_registry_fifo.py.
       Here each held job snapshots the real sampler registration sequence. */
    assert(g_registry_njobs < 128);
    g_registry_jobs[g_registry_njobs++] = (__typeof__(*g_registry_jobs)){id, 1, g_sregs, 0};
}
static void equal(int sid, uintptr_t expected) {
    VkSampler oracle = vk_samp_by_id(sid);
    assert((uintptr_t)oracle == expected);
    assert(samp_cached(sid) == oracle);
    checks++;
}
int main(void) {
    g_registry_jobs = calloc(128, sizeof *g_registry_jobs);
    assert(g_registry_jobs);
    retain(1);                 /* zero registrations must not mean latest */
    reg(3, 10); retain(2);      /* older held FIFO job */
    reg(3, 20); retain(3);      /* newer held FIFO job */
    uint64_t newest_gen = g_samp_gen;
    logical = 0; current_job = 2;
    equal(3, 11);               /* resolves old version at already-new generation */
    /* Explicit sequences must follow the recorded bind, independent of job. */
    for (unsigned repeat = 0; repeat < 2; repeat++) {
        assert((uintptr_t)samp_snapshot_cached(3, 2, 0) == 21);
        assert((uintptr_t)samp_snapshot_cached(3, 1, 0) == 11);
        assert(samp_snapshot_cached(3, 1, 1) == vk_samp_at(3, 1, 1));
        g_set_epoch++;
    }
    unsigned before = native_lookups;
    for (int i = 0; i < 64; i++) equal(3, 11);
    assert(native_lookups == before); /* preserve same-job cheap cache hits */
    current_job = 3;
    equal(3, 21);               /* old logical-only key returns sampler10 here */
    assert(g_samp_gen == newest_gen);
    current_job = 1; equal(3, 0);
    current_job = 0; equal(3, 21);

    /* History survives more than the old three-version ring. All jobs are held
       before replay, so the global generation is fixed across these lookups. */
    for (unsigned i = 0; i < 24; i++) { reg(3, 30 + i); retain(4 + i); }
    newest_gen = g_samp_gen;
    for (int mode = 0; mode < 2; mode++) {
        logical = mode;
        for (int i = 23; i >= 0; i--) {
            current_job = 4 + (unsigned)i;
            equal(3, 31 + (unsigned)i);
            assert(g_samp_gen == newest_gen);
            before = native_lookups;
            equal(3, 31 + (unsigned)i);
            assert(native_lookups == before);
        }
    }
    /* Same job, registration change: refresh the cache but retain the old
       snapshot. No job selects the newest implicit registration. */
    logical = 0; current_job = 2; equal(3, 11);
    reg(3, 80); before = native_lookups;
    equal(3, 11); assert(native_lookups == before + 1);
    current_job = 0; equal(3, 81);
    reg(1027, 90); retain(28); current_job = 28;
    equal(3, 81); equal(1027, 91); equal(3, 81); /* same cache bucket, different ID */
    equal(77, 0); /* absent sampler */
    current_job = 1; equal(1027, 0); /* not registered at captured zero sequence */

    for (int sid = 0; sid < g_nsreg; sid++) free(g_shistory[sid].v);
    free(g_shistory); free(g_sreg); free(g_sreg_ok); free(g_samp);
    free(g_sseq); free(g_sold); free(g_registry_jobs);
    free(g_samp_cache.keys); free(g_samp_cache.vals);
    printf("sampler snapshot cache: %u actual-source checks PASS; FIFO/logical/inline, history, generation, collisions, hits\n", checks);
}
"""
code = prefix + decl + "\n" + jobdecl + "\n" + actual + "\n" + suffix.replace("CACHE", cache + "\n" + function(ex, "static VkSampler samp_snapshot_cached("))
OUT.mkdir(parents=True, exist_ok=True)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
c = OUT / "sampler-snapshot-cache.c"
binary = OUT / "sampler-snapshot-cache"
c.write_text(code)
cmd = ["cc", "-std=gnu11", "-O1", "-g", "-Wall", "-Wextra",
       "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-pthread",
       "-I"+str(ROOT/"nxnative/dm/gfx/nvn"),
       "-I"+str(ROOT/"nxnative/dm/gfx/nvn/include")]
subprocess.run(cmd + [str(c), "-o", str(binary)], check=True)
env = os.environ.copy()
env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
run = subprocess.run([str(binary)], env=env, capture_output=True, text=True, timeout=30)
(OUT/"sampler-snapshot-cache-asan.log").write_text(run.stdout+run.stderr)
print(run.stdout+run.stderr, end="")
if run.returncode:
    raise SystemExit(run.returncode)
old, new = "uint64_t job = nvn_replaying_job();", "uint64_t job = nvn_logical_queues_on() ? nvn_replaying_job() : 0;"
assert cache.count(old) == 1
negative = code.replace(cache, cache.replace(old, new, 1), 1)
nc, nb = OUT/"sampler-snapshot-cache-old.c", OUT/"sampler-snapshot-cache-old"
nc.write_text(negative)
subprocess.run(cmd + [str(nc), "-o", str(nb)], check=True)
bad = subprocess.run([str(nb)], env=env, capture_output=True, text=True, timeout=30)
(OUT/"sampler-snapshot-cache-old-negative.log").write_text(bad.stdout+bad.stderr)
assert bad.returncode != 0 and "samp_cached(sid) == oracle" in bad.stderr, bad.stderr
print("old logical-only job-key negative control rejected")
(OUT/"sampler-snapshot-cache-manifest.json").write_text(json.dumps({
    "status": "PASS",
    "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (EXEC, TEX)},
    "negative_control": "Restore exact pre-fix logical-only job-key expression in actual samp_cached",
    "scope": "Actual sampler registration, historical lookup, hash cache and samp_cached; held-job snapshots and native VkSampler creation modeled; no GPU or flower attribution",
    "leak_check": "enabled; all fixture-owned production history/hash arrays released",
}, indent=2)+"\n")
