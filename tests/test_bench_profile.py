"""Exercise the isolated runner without contacting a device."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[1] / "devtools/bench_profile.py"


class BenchProfileTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("bench_profile", RUNNER)
        self.runner = importlib.util.module_from_spec(spec)
        device = SimpleNamespace(PKG="test.app", FILES="/test/files")
        with patch.dict(sys.modules, device=device), patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(self.runner)

    def test_short_cache_delay_is_isolated_and_overridable(self):
        b = self.runner
        with patch.object(b, "app_lib_dir", return_value="/test/lib"), \
             patch.object(b, "sh") as shell:
            for overrides, expected in [([], "5"), (["DM_VK_PCACHE_SAVE_DELAY_S=90"], "90")]:
                b.stash_daily("warm", None, None, overrides, 1100)
                script = shell.call_args.args[0]
                env = script.split("<< 'EOF_BENCH_ENV'")[1].split("EOF_BENCH_ENV")[0]
                values = dict(line.split("=", 1) for line in env.splitlines() if "=" in line)
                self.assertEqual(values["DM_VK_PCACHE_SAVE_DELAY_S"], expected)
                self.assertIn("cat >> /test/files/env.txt", script)

    def test_history_prewarm_is_opt_in(self):
        b = self.runner
        with patch.object(b, "app_lib_dir", return_value="/test/lib"), patch.object(b, "sh") as shell:
            for enabled in (False, True):
                b.stash_daily("saved", None, None, [], 1100, prewarm_recorded=enabled)
                env = shell.call_args.args[0].split("<< 'EOF_BENCH_ENV'")[1].split("EOF_BENCH_ENV")[0]
                self.assertEqual("DM_VK_NOPREWARM=" in env, not enabled)
                self.assertEqual("DM_VK_PREWARM=0" in env, not enabled)
                self.assertEqual("DM_VK_COMPUTE_MET_AHEAD=1" in env, enabled)
                self.assertIn("DM_VK_COMPUTE_FILL=0", env)
                self.assertIn("DM_VK_GPL_WARM=0", env)

    def test_prewarm_rejects_even_a_zero_disable_flag_before_reserving(self):
        b = self.runner
        args = SimpleNamespace(tag="saved", prewarm_recorded=True, env=["DM_VK_NOPREWARM=0"])
        with patch.object(b, "stash_exists", return_value=False), patch.object(b, "sh") as shell:
            with self.assertRaisesRegex(SystemExit, "NOPREWARM"):
                b.cmd_run(args)
            shell.assert_not_called()

    def test_button_input_requires_focus_before_every_press(self):
        import subprocess
        b = self.runner
        with patch.object(b, "sh", return_value="") as shell, patch.object(b, "device_temp_c", return_value=40), \
             patch.object(b.time, "sleep"):
            b.run_pass("focus", 0, 3, 0, 0, None)
        script, = [c.args[0] for c in shell.call_args_list if "input keyevent 96" in c.args[0]]
        for focus, expected in [("test.app", 3), ("test.app.extra", 0), ("other.test.app", 0),
                                ("null", 0), ("switch", 1)]:
            with self.subTest(focus=focus):
                fake = """
dumpsys() {
  name=$target
  if [ "$name" = switch ] && [ "$i" = 0 ]; then name=test.app; fi
  if [ "$name" = null ]; then echo "mCurrentFocus=null"; return; fi
  echo "  mCurrentFocus=Window{abc u0 $name/android.app.NativeActivity}"
}
input() { echo "$*"; }
"""
                result = subprocess.run(["sh", "-c", "target=" + focus + "\n" + fake + script], capture_output=True, text=True)
                self.assertEqual(result.stdout.splitlines(), ["keyevent 96"] * expected)
                self.assertEqual(result.returncode, 0 if expected == 3 else 1)

    def test_screenshot_transfer_cannot_extend_measurement(self):
        b = self.runner
        calls = []

        def shell(command, **kwargs):
            calls.append(command)
            return ""

        with patch.object(b, "sh", side_effect=shell), patch.object(b, "device_temp_c", return_value=45), \
             patch.object(b.time, "sleep"), patch.object(b, "adb", side_effect=lambda args: calls.append(args[0])):
            b.run_pass("sample", 0, 0, 0, 0, "out.png")
        self.assertIn("gpuclk", calls[-5])
        self.assertIn("log.txt", calls[-4])
        self.assertIn("screencap", calls[-3])
        self.assertEqual(calls[-2:], ["am force-stop test.app", "pull"])

    def test_refused_run_does_not_restore_another_benchmark(self):
        b = self.runner
        for existing in (True, False):
            with patch.object(b, "stash_exists", return_value=existing), \
                 patch.object(b, "sh", return_value="BUSY"), \
                 patch.object(b, "restore_daily") as restore, self.assertRaises(SystemExit):
                b.cmd_run(SimpleNamespace(tag="test"))
            restore.assert_not_called()

    def test_owned_run_restores_on_interruption(self):
        b = self.runner
        args = SimpleNamespace(tag="test", host=None, driver=None, env=[], gpu_freq=1100)
        with patch.object(b, "stash_exists", return_value=False), patch.object(b, "sh", return_value="OK"), \
             patch.object(b, "stash_daily", side_effect=KeyboardInterrupt), \
             patch.object(b, "restore_daily") as restore, self.assertRaises(KeyboardInterrupt):
            b.cmd_run(args)
        restore.assert_called_once_with()

    def test_roster_and_crash_markers_are_per_tag(self):
        import subprocess
        import tempfile
        b = self.runner
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b.device.FILES = tmp
            b.TMP_DIR = str(root / "bench")
            def shell(script, **kw):
                return subprocess.run(["sh", "-c", "am() { :; }; svc() { :; };\n" + script],
                                      capture_output=True, text=True, check=True).stdout
            for index, name in enumerate((b.DAILY_FILES + " " + b.ROSTER).split()):
                if index % 2 or name in ("env.txt", "vk_pipelines.bin"):
                    (root / name).write_text("daily")
            original = {f.name: (f.read_bytes(), f.stat().st_ino) for f in root.iterdir()}
            with patch.object(b, "app_lib_dir", return_value=tmp), patch.object(b, "sh", side_effect=shell):
                for tag in ("first", "other", "first"):
                    Path(b.TMP_DIR).mkdir()
                    b.stash_daily(tag, None, None, [], 1100)
                    for name in b.BENCH_FILES.split():
                        f = root / name
                        if f.exists():
                            self.assertEqual(f.read_text(), tag)
                        f.write_text(tag)
                    b.save_bench_cache(tag)
                    b.restore_daily()
                    self.assertEqual({f.name: (f.read_bytes(), f.stat().st_ino)
                                      for f in root.iterdir() if f.is_file()}, original)
                warm = root / b.CACHE_REL / "first/vk_pipeline_cache.bin"
                warm.chmod(0o600)
                import os
                os.utime(warm, (1234567890, 1234567890))
                # An interrupted run must not consume a previously warmed tag.
                Path(b.TMP_DIR).mkdir()
                b.stash_daily("first", None, None, [], 0)
                active = root / "vk_pipeline_cache.bin"
                self.assertEqual(active.stat().st_mtime_ns, warm.stat().st_mtime_ns)
                self.assertEqual(active.stat().st_mode, warm.stat().st_mode)
                self.assertNotEqual(active.stat().st_ino, warm.stat().st_ino)
                (root / "vk_pipeline_cache.bin").write_text("incomplete")
                (root / "vk_pipelines.skip").unlink()
                b.restore_daily()
                Path(b.TMP_DIR).mkdir()
                b.stash_daily("first", None, None, [], 0)
                self.assertEqual((root / "vk_pipeline_cache.bin").read_text(), "first")
                self.assertEqual((root / "vk_pipelines.skip").read_text(), "first")
                (root / "vk_pipelines.skip").unlink()
                b.save_bench_cache("first")
                b.restore_daily()
                self.assertFalse((root / b.CACHE_REL / "first/vk_pipelines.skip").exists())
                self.assertEqual({f.name: (f.read_bytes(), f.stat().st_ino)
                                  for f in root.iterdir() if f.is_file()}, original)
                # A failure before the move loop finished must leave untouched files alone.
                Path(b.TMP_DIR).mkdir()
                (Path(b.TMP_DIR) / "tracked").touch()
                (root / b.STASH_REL).mkdir()
                (root / "env.txt").rename(root / b.STASH_REL / "env.txt")
                b.restore_daily()
                self.assertEqual({f.name: (f.read_bytes(), f.stat().st_ino)
                                  for f in root.iterdir() if f.is_file()}, original)
