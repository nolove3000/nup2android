"""Regression tests for Switch 2 generalization features:
- g_fd.tbl != 0 fast-storage admission/refusal (gfx_vk_fast_storage.inc)
- format-driven HDR vs UNORM SGSR 1 upscaler auto-selection (gfx_vk_exec.c)
- generalized per-bit OP_BARRIER narrowing (DM_VK_BAR_NARROW=5)
- DK Bananza live per-frame DRS hook (loader.c + hle_framecap.c)
"""
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestSwitch2GeneralizationGuards(unittest.TestCase):
    def test_fast_storage_allows_reusable_material_table(self):
        src = (ROOT / "nxnative/dm/android/gfx_vk_fast_storage.inc").read_text(encoding="utf-8")
        # Blanket refusal on g_fd.tbl must be lifted for pool-backed shared tables (handle_table == 0 && TFR_OK)
        self.assertNotIn("if (g_fd.tbl) return fd_storage_refuse(FS_SHADER);", src)
        self.assertIn("TFR_OK", src)
        self.assertIn("vk_ubd_pending", src)

    def test_format_driven_sgsr_color_space_auto_selection(self):
        src = (ROOT / "nxnative/dm/android/gfx_vk_exec.c").read_text(encoding="utf-8")
        self.assertIn("VK_FORMAT_B10G11R11_UFLOAT_PACK32", src)
        self.assertIn("VK_FORMAT_R16G16B16A16_SFLOAT", src)
        self.assertIn("VK_FORMAT_R32G32B32A32_SFLOAT", src)

    def test_generalized_per_bit_op_barrier_narrowing(self):
        src = (ROOT / "nxnative/dm/android/gfx_vk_exec.c").read_text(encoding="utf-8")
        # DM_VK_BAR_NARROW=5 handles all NVNbarrierBits 0x01..0xff (including 0x80 ZCULL, 0x13, 0x21, 0x92, 0x97, 0x9)
        self.assertIn("bn >= 5 && bits && !(bits & ~0xff)", src)
        self.assertIn("bn2 >= 5 && bits && !(bits & ~0xff)", src)
        self.assertIn("bits & 0x80", src)

    def test_dk_live_drs_hook_and_presets(self):
        ld = (ROOT / "nxnative/dm/host/loader.c").read_text(encoding="utf-8")
        fc = (ROOT / "nxnative/dm/host/hle_framecap.c").read_text(encoding="utf-8")
        self.assertIn("install_dk_live_drs", ld)
        self.assertIn("dm_dk_live_rate_ptr", ld)
        self.assertIn("0x38de2c", ld)
        self.assertIn("0x38df08", ld)
        self.assertIn("0x1e20cd00u", ld)
        self.assertIn("dk_live_rate_sync", fc)
        # Verify DK android.tsv defaults to SGSR 1 while keeping Cubic/Bilinear available
        dk_tsv = (ROOT / "nxnative/dm/games/040074A01BF12000/android.tsv").read_text(encoding="utf-8")
        self.assertIn("env\tDM_VK_UPSCALER_FILTER=sgsr", dk_tsv)


if __name__ == "__main__":
    unittest.main()
