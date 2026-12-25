"""The packaged-texture hash: deterministic, sensitive to every byte and the length, and fast lanes cover all tails."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class PkgHash(unittest.TestCase):
    @unittest.skipUnless(host_cc.posix() and host_cc.sanitizers(), "needs POSIX and C sanitizers")
    def test_hash(self):
        src = (ROOT / "nxnative/dm/android/gfx_vk_tex.c").read_text(encoding="utf-8")
        start = src.index("static uint64_t pkg_hash(const uint8_t *m, size_t n) {")
        fn = src[start:src.index("\n}\n", start) + 3]
        code = r"""
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
FUNCTION
int main(void) {
    enum { N = 4096 + 77 };
    uint8_t *a = malloc(N + 8), *b = malloc(N + 8);
    for (int i = 0; i < N; i++) a[i] = (uint8_t)(i * 131 + 7);
    for (size_t n = 0; n <= N; n += (n < 200 ? 1 : 61)) {
        memcpy(b + 1, a, n);   /* unaligned copy hashes the same */
        assert(pkg_hash(a, n) == pkg_hash(b + 1, n));
        for (size_t j = 0; j < n; j += (n < 200 ? 1 : 97)) {   /* every position changes it */
            b[1 + j] ^= 0x10; assert(pkg_hash(b + 1, n) != pkg_hash(a, n)); b[1 + j] ^= 0x10;
        }
    }
    memset(b, 0, N); assert(pkg_hash(b, 64) != pkg_hash(b, 72));   /* zero tails still count */
    /* swapping two words in different lanes changes it */
    memcpy(b, a, N); uint64_t w0, w1; memcpy(&w0, b, 8); memcpy(&w1, b + 8, 8); memcpy(b, &w1, 8); memcpy(b + 8, &w0, 8);
    assert(pkg_hash(a, N) != pkg_hash(b, N));
    free(a); free(b); return 0;
}
""".replace("FUNCTION", fn)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h.c"; exe = path.with_suffix("")
            path.write_text(code, encoding="utf-8")
            subprocess.run(["cc", "-std=gnu11", "-O1", "-fsanitize=address,undefined", str(path), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
