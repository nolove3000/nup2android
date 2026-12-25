"""Exercise the Android completion fence without a Vulkan device."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc

SOURCE = Path(__file__).resolve().parents[1] / "nxnative/dm/android/gfx_vk_core.c"


@unittest.skipUnless(shutil.which("cc") and host_cc.posix(), "POSIX compiler required")
class FencePoll(unittest.TestCase):
    def test_poll_wait_and_publication(self):
        source = SOURCE.read_text(encoding="utf-8")
        getter = next(line for line in source.splitlines() if line.startswith("uint64_t vk_fence_done(void) {"))
        start = source.index("int mtl_wait(uint64_t fence, uint64_t timeout_ns) {")
        wait = source[start:source.index("void mtl_finish(", start)]
        code = r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>
#include <time.h>
static pthread_mutex_t g_done_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_done_cv = PTHREAD_COND_INITIALIZER;
static uint64_t g_done;
static int report;
static atomic_int sleeps;
static int counted_wait(pthread_cond_t *cv, pthread_mutex_t *mu, const struct timespec *dl) {
    atomic_fetch_add(&sleeps, 1);
    return pthread_cond_timedwait(cv, mu, dl);
}
#define pthread_cond_timedwait counted_wait
""" + getter + "\n" + wait + r"""
#undef pthread_cond_timedwait
static void *publish(void *arg) {
    (void)arg;
    while (atomic_load(&sleeps)==0) {}
    pthread_mutex_lock(&g_done_mu);
    report = 42;
    __atomic_store_n(&g_done, 11, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&g_done_cv);
    pthread_mutex_unlock(&g_done_mu);
    return NULL;
}
int main(void) {
    assert(mtl_wait(0, UINT64_MAX));
    assert(!mtl_wait(1, 0));
    assert(!atomic_load(&sleeps));
    assert(!mtl_wait(1, 1000000));
    assert(atomic_load(&sleeps)>0);
    atomic_store(&sleeps, 0);
    pthread_t t;
    assert(!pthread_create(&t, NULL, publish, NULL));
    assert(mtl_wait(11, UINT64_MAX) && report==42);
    assert(!pthread_join(t, NULL));
    // A completed fence and a poll must work even while publication owns the lock.
    pthread_mutex_lock(&g_done_mu);
    assert(mtl_wait(11, 0) && mtl_wait(10, UINT64_MAX));
    assert(!mtl_wait(12, 0));
    pthread_mutex_unlock(&g_done_mu);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "poll"
            subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-pthread",
                            "-x", "c", "-", "-o", str(exe)], input=code, text=True, check=True)
            subprocess.run([str(exe)], timeout=10, check=True)
