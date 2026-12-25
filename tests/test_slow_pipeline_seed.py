from collections import Counter
import struct
import tempfile
import unittest
from pathlib import Path

from devtools.slow_pipeline_seed import costs, select


class SlowPipelineSeed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "roster"
        self.header = struct.pack("<4sI", b"PPE1", 32)
        self.a = struct.pack("<4Q", 1, 2, 0, 7)
        self.b = struct.pack("<4Q", 1, 2, 0, 8)
        self.c = struct.pack("<4Q", 1, 2, 3, 9)
        self.path.write_bytes(self.header + self.c + self.a + self.b + self.a)
        log = self.path.with_name("log")
        log.write_text("".join(
            f"[vk] pipeline built on the replay thread in {ms} ms "
            f"(shaders {1:016x} {2:016x} {gs:016x}; present 57)\n"
            for ms, gs in [(200, 3), (150, 0), (140, 0), (99, 3), (900, 4)]
        ))
        self.elapsed = costs([log], 100)

    def test_rank_distinct_full_records_by_cumulative_cost(self):
        self.assertEqual(self.elapsed[(1, 2, 3)], 200)
        self.assertEqual(select(self.path, self.elapsed, 3),
                         (self.header + self.a + self.b + self.c, 2, 3))

    def test_do_not_split_a_family(self):
        self.assertEqual(select(self.path, self.elapsed, 1), (self.header + self.c, 1, 1))
        self.assertEqual(select(self.path, self.elapsed, 2), (self.header + self.a + self.b, 1, 2))

    def test_bad_or_unmatched_input(self):
        for data in (b"", b"bad!" + self.header[4:], b"PPE1" + bytes(4),
                     self.header + self.a[:-1], self.header + bytes(32)):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.path.write_bytes(data)
                select(self.path, self.elapsed, 8)

    def test_route_delta_includes_unlogged_states_only_from_target(self):
        before = self.path.with_name("before")
        after = self.path.with_name("after")
        before.write_bytes(self.header + self.a + self.c)
        after.write_bytes(self.header + self.a + self.b + self.b + bytes(32) + self.c)
        elapsed = self.elapsed.copy()
        del elapsed[(1, 2, 0)]
        result = select(self.path, elapsed, 4, baseline=before, after=after)
        self.assertEqual(result, (self.header + self.c + self.b, 1, 2))
        # Route entries must not reintroduce a partial family that exceeded the limit.
        with self.assertRaises(ValueError):
            select(self.path, Counter({(1, 2, 0): 7}),
                   1, baseline=before, after=after)
        with self.assertRaises(ValueError):
            select(self.path, elapsed, 4, after=after)
        after.write_bytes(struct.pack("<4sI", b"PPE1", 64))
        with self.assertRaises(ValueError):
            select(self.path, elapsed, 4, baseline=before, after=after)
