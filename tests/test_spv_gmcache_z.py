import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GMCACHE_H = ROOT / "nxnative/dm/android/spv_gmcache.h"

# Minimal valid SPIR-V 1.3 module containing one read-only PhysicalStorageBuffer helper
# and one write PhysicalStorageBuffer helper in the translator's standard form.
SPVASM = """
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %tab_struct BufferBlock
               OpMemberDecorate %tab_struct 0 Offset 0
               OpDecorate %uarr ArrayStride 4
               OpDecorate %tab DescriptorSet 0
               OpDecorate %tab Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %ulong = OpTypeInt 64 0
       %bool = OpTypeBool
     %v2uint = OpTypeVector %uint 2
       %uarr = OpTypeRuntimeArray %uint
 %tab_struct = OpTypeStruct %uarr
 %ptr_u_tab  = OpTypePointer Uniform %tab_struct
 %ptr_u_uint = OpTypePointer Uniform %uint
  %ptr_p_u32 = OpTypePointer Private %uint
  %ptr_f_int = OpTypePointer Function %int
 %ptr_f_bool = OpTypePointer Function %bool
%ptr_psb_u32 = OpTypePointer PhysicalStorageBuffer %uint
       %fn_r = OpTypeFunction %int %ptr_f_int %ptr_f_int
       %fn_w = OpTypeFunction %void %ptr_f_int %ptr_f_int %ptr_f_int
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
      %int_2 = OpConstant %int 2
      %int_3 = OpConstant %int 3
      %int_4 = OpConstant %int 4
      %int_5 = OpConstant %int 5
      %int_8 = OpConstant %int 8
     %uint_0 = OpConstant %uint 0
       %true = OpConstantTrue %bool
      %false = OpConstantFalse %bool
        %tab = OpVariable %ptr_u_tab Uniform
    %idx_var = OpVariable %ptr_p_u32 Private %uint_0
   %idx_var2 = OpVariable %ptr_p_u32 Private %uint_0

     %read_h = OpFunction %int None %fn_r
         %p0 = OpFunctionParameter %ptr_f_int
         %p1 = OpFunctionParameter %ptr_f_int
         %l0 = OpLabel
       %flag = OpVariable %ptr_f_bool Function
        %cur = OpLoad %uint %idx_var
       %base = OpIMul %int %int_0 %int_8
        %i0  = OpIAdd %int %base %int_0
        %i1  = OpIAdd %int %base %int_1
        %i2  = OpIAdd %int %base %int_2
        %i3  = OpIAdd %int %base %int_3
        %a0  = OpAccessChain %ptr_u_uint %tab %int_0 %i0
        %v0  = OpLoad %uint %a0
        %a1  = OpAccessChain %ptr_u_uint %tab %int_0 %i1
        %v1  = OpLoad %uint %a1
        %a2  = OpAccessChain %ptr_u_uint %tab %int_0 %i2
        %v2  = OpLoad %uint %a2
        %a3  = OpAccessChain %ptr_u_uint %tab %int_0 %i3
        %v3  = OpLoad %uint %a3
               OpStore %flag %false
               OpSelectionMerge %l2 None
               OpBranchConditional %true %l1 %l2
         %l1 = OpLabel
               OpStore %idx_var %uint_0
        %fnd = OpIMul %int %int_1 %int_8
        %a4x = OpAccessChain %ptr_u_uint %tab %int_0 %fnd
        %a5x = OpAccessChain %ptr_u_uint %tab %int_0 %int_1
        %a6x = OpAccessChain %ptr_u_uint %tab %int_0 %int_2
               OpBranch %l2
         %l2 = OpLabel
        %i4  = OpIAdd %int %base %int_4
        %i5  = OpIAdd %int %base %int_5
        %a4  = OpAccessChain %ptr_u_uint %tab %int_0 %i4
        %v4  = OpLoad %uint %a4
        %a5  = OpAccessChain %ptr_u_uint %tab %int_0 %i5
        %v5  = OpLoad %uint %a5
        %alo = OpLoad %int %p0
        %ahi = OpLoad %int %p1
       %alou = OpBitcast %uint %alo
       %ahiu = OpBitcast %uint %ahi
        %v2a = OpCompositeConstruct %v2uint %alou %ahiu
        %u64 = OpBitcast %ulong %v2a
        %ptr = OpConvertUToPtr %ptr_psb_u32 %u64
        %val = OpLoad %uint %ptr Aligned 4
       %vali = OpBitcast %int %val
               OpReturnValue %vali
               OpFunctionEnd

    %write_h = OpFunction %void None %fn_w
        %wp0 = OpFunctionParameter %ptr_f_int
        %wp1 = OpFunctionParameter %ptr_f_int
        %wp2 = OpFunctionParameter %ptr_f_int
        %wl0 = OpLabel
      %wflag = OpVariable %ptr_f_bool Function
       %wcur = OpLoad %uint %idx_var2
      %wbase = OpIMul %int %int_0 %int_8
       %wi0  = OpIAdd %int %wbase %int_0
       %wi1  = OpIAdd %int %wbase %int_1
       %wi2  = OpIAdd %int %wbase %int_2
       %wi3  = OpIAdd %int %wbase %int_3
       %wa0  = OpAccessChain %ptr_u_uint %tab %int_0 %wi0
       %wv0  = OpLoad %uint %wa0
       %wa1  = OpAccessChain %ptr_u_uint %tab %int_0 %wi1
       %wv1  = OpLoad %uint %wa1
       %wa2  = OpAccessChain %ptr_u_uint %tab %int_0 %wi2
       %wv2  = OpLoad %uint %wa2
       %wa3  = OpAccessChain %ptr_u_uint %tab %int_0 %wi3
       %wv3  = OpLoad %uint %wa3
               OpStore %wflag %false
               OpSelectionMerge %wl2 None
               OpBranchConditional %true %wl1 %wl2
        %wl1 = OpLabel
               OpStore %idx_var2 %uint_0
       %wfnd = OpIMul %int %int_1 %int_8
       %wa4x = OpAccessChain %ptr_u_uint %tab %int_0 %wfnd
       %wa5x = OpAccessChain %ptr_u_uint %tab %int_0 %int_1
       %wa6x = OpAccessChain %ptr_u_uint %tab %int_0 %int_2
               OpBranch %wl2
        %wl2 = OpLabel
       %wi4  = OpIAdd %int %wbase %int_4
       %wi5  = OpIAdd %int %wbase %int_5
       %wa4  = OpAccessChain %ptr_u_uint %tab %int_0 %wi4
       %wv4  = OpLoad %uint %wa4
       %wa5  = OpAccessChain %ptr_u_uint %tab %int_0 %wi5
       %wv5  = OpLoad %uint %wa5
       %walo = OpLoad %int %wp0
       %wahi = OpLoad %int %wp1
       %wval = OpLoad %int %wp2
      %walou = OpBitcast %uint %walo
      %wahiu = OpBitcast %uint %wahi
      %wvalu = OpBitcast %uint %wval
       %wv2a = OpCompositeConstruct %v2uint %walou %wahiu
       %wu64 = OpBitcast %ulong %wv2a
       %wptr = OpConvertUToPtr %ptr_psb_u32 %wu64
               OpStore %wptr %wvalu Aligned 4
               OpReturn
               OpFunctionEnd

       %main = OpFunction %void None %fn
         %ml = OpLabel
         %x0 = OpVariable %ptr_f_int Function
         %x1 = OpVariable %ptr_f_int Function
         %x2 = OpVariable %ptr_f_int Function
               OpStore %x0 %int_0
               OpStore %x1 %int_0
               OpStore %x2 %int_1
        %res = OpFunctionCall %int %read_h %x0 %x1
       %wres = OpFunctionCall %void %write_h %x0 %x1 %x2
               OpReturn
               OpFunctionEnd
"""


class TestSpvGmcacheBranchlessZeroPage(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc") and shutil.which("spirv-as") and shutil.which("spirv-val") and shutil.which("spirv-dis"), "requires cc + spirv-tools")
    def test_branchless_read_helper_and_keep_write_helper(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "in.spvasm").write_text(SPVASM)
            subprocess.run(["spirv-as", "--target-env", "vulkan1.1", str(d / "in.spvasm"), "-o", str(d / "in.spv")], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(d / "in.spv")], check=True)
            (d / "harness.c").write_text(f"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "{GMCACHE_H}"
int main(int argc, char **argv) {{ (void)argc;
    FILE *f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *w = malloc(sz); fread(w, 1, sz, f); fclose(f);
    size_t n = sz / 4; int why = -1;
    uint32_t *sc = calloc(4 * (size_t)w[3] + 16, 4);
    size_t cap = n + SPV_GMCACHE_EXTRA(SPV_GMCACHE_MAX) + 4096;
    uint32_t *o = malloc(cap * 4);
    uint64_t ident[3] = {{ 0x1020000000ULL, 0x2280000000ULL, 1 }};
    size_t k = spv_gmcache_z(w, n, sc, o, cap, &why, ident, 0x101fff0000ULL);
    if (!k || why != 0) {{ fprintf(stderr, "failed k=%zu why=%d", k, why); return 1; }}
    FILE *of = fopen(argv[2], "wb"); fwrite(o, 4, k, of); fclose(of);
    return 0;
}}
""")
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-misleading-indentation", str(d / "harness.c"), "-o", str(d / "harness")], check=True)
            subprocess.run([str(d / "harness"), str(d / "in.spv"), str(d / "out.spv")], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(d / "out.spv")], check=True)
            dis = subprocess.check_output(["spirv-dis", str(d / "out.spv")]).decode()
            # Read helper must be branchless (OpISub + OpULessThan + OpSelect to zero page, no OpBranchConditional)
            self.assertIn("OpSelect %ulong", dis)
            self.assertIn("69256347648", dis)  # 0x101fff0000
            # Write helper must still retain its conditional branch guard
            self.assertEqual(dis.count("OpBranchConditional"), 1)



    @unittest.skipUnless(shutil.which("cc") and shutil.which("spirv-as") and shutil.which("spirv-val") and shutil.which("spirv-dis"), "requires cc + spirv-tools")
    def test_write_only_and_zero_gpu_off_and_non_ident(self):
        # Regression test: a shader with ONLY write/atomic helpers (zp_u64_ty == 0) under ident!=NULL,
        # plus spv_gmcache_x (zero_gpu == 0) and spv_gmcache (ident == NULL) must all pass spirv-val.
        write_only = SPVASM.replace(
            "%res = OpFunctionCall %int %read_h %x0 %x1\n", ""
        )
        # Drop read_h definition cleanly
        a = write_only.index("     %read_h = OpFunction")
        b = write_only.index("    %write_h = OpFunction")
        write_only = write_only[:a] + write_only[b:]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "wo.spvasm").write_text(write_only)
            (d / "mix.spvasm").write_text(SPVASM)
            subprocess.run(["spirv-as", "--target-env", "vulkan1.1", str(d / "wo.spvasm"), "-o", str(d / "wo.spv")], check=True)
            subprocess.run(["spirv-as", "--target-env", "vulkan1.1", str(d / "mix.spvasm"), "-o", str(d / "mix.spv")], check=True)
            (d / "harness.c").write_text(f"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "{GMCACHE_H}"
int main(int argc, char **argv) {{ (void)argc;
    FILE *f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *w = malloc(sz); fread(w, 1, sz, f); fclose(f);
    size_t n = sz / 4; int why = -1;
    uint32_t *sc = calloc(4 * (size_t)w[3] + 16, 4);
    size_t cap = n + SPV_GMCACHE_EXTRA(SPV_GMCACHE_MAX) + 4096;
    uint32_t *o = malloc(cap * 4);
    int mode = atoi(argv[3]);
    uint64_t ident[3] = {{ 0x1020000000ULL, 0x2280000000ULL, 1 }};
    size_t k = 0;
    if (mode == 0) k = spv_gmcache_z(w, n, sc, o, cap, &why, ident, 0x101fff0000ULL);
    else if (mode == 1) k = spv_gmcache_x(w, n, sc, o, cap, &why, ident);
    else k = spv_gmcache(w, n, sc, o, cap, &why);
    if (!k || why != 0) {{ fprintf(stderr, "mode %d failed k=%zu why=%d", mode, k, why); return 1; }}
    FILE *of = fopen(argv[2], "wb"); fwrite(o, 4, k, of); fclose(of);
    return 0;
}}
""")
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-misleading-indentation", str(d / "harness.c"), "-o", str(d / "harness")], check=True)
            for inp, mode in [("wo.spv", "0"), ("wo.spv", "1"), ("mix.spv", "1"), ("mix.spv", "2")]:
                out = d / f"out_{inp}_{mode}.spv"
                subprocess.run([str(d / "harness"), str(d / inp), str(out), mode], check=True)
                subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(out)], check=True)

if __name__ == "__main__":
    unittest.main()
