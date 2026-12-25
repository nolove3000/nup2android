"""Exercise the optional GS halfword store helper with a synthetic SSBO."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE = """OpCapability Shader
OpCapability Geometry
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %main "main"
OpExecutionMode %main InputPoints
OpExecutionMode %main OutputPoints
OpExecutionMode %main OutputVertices 1
OpDecorate %array ArrayStride 4
OpDecorate %block BufferBlock
OpMemberDecorate %block 0 Offset 0
OpDecorate %buf Binding 7
OpDecorate %buf DescriptorSet 2
%void = OpTypeVoid
%bool = OpTypeBool
%i = OpTypeInt 32 1
%u = OpTypeInt 32 0
%array = OpTypeRuntimeArray %u
%block = OpTypeStruct %array
%storage = OpTypePointer Uniform %block
%ptr = OpTypePointer Uniform %u
%pi = OpTypePointer Function %i
%pu = OpTypePointer Function %u
%pb = OpTypePointer Function %bool
%entry = OpTypeFunction %void
%writer = OpTypeFunction %void %pi %pi
%zero = OpConstant %i 0
%one = OpConstant %i 1
%two = OpConstant %i 2
%three = OpConstant %i 3
%bits = OpConstant %u 16
%device = OpConstant %u 1
%nil = OpConstant %u 0
%yes = OpConstantTrue %bool
%no = OpConstantFalse %bool
%buf = OpVariable %storage Uniform
%main = OpFunction %void None %entry
%start = OpLabel
%addr = OpVariable %pi Function
%data = OpVariable %pi Function
OpStore %addr %two
OpStore %data %three
%call = OpFunctionCall %void %put %addr %data
OpReturn
OpFunctionEnd
%put = OpFunction %void None %writer
%a = OpFunctionParameter %pi
%d = OpFunctionParameter %pi
%begin = OpLabel
%word = OpVariable %pu Function
%old = OpVariable %pi Function
%prev = OpVariable %pu Function
%done = OpVariable %pb Function
OpStore %done %no
%byte = OpLoad %i %a
%q = OpShiftRightLogical %i %byte %two
%w = OpBitcast %u %q
OpStore %word %w
%index = OpLoad %u %word
%ix = OpBitcast %i %index
%p = OpAccessChain %ptr %buf %zero %ix
%read = OpAtomicOr %u %p %device %nil %nil
%init = OpBitcast %i %read
OpStore %old %init
OpBranch %header
%header = OpLabel
OpLoopMerge %out %again None
OpBranch %body
%body = OpLabel
%iu = OpLoad %u %word
%ii = OpBitcast %i %iu
%dest = OpAccessChain %ptr %buf %zero %ii
%before = OpLoad %i %old
%compare = OpBitcast %u %before
%base = OpLoad %i %old
%ubase = OpBitcast %u %base
%value = OpLoad %i %d
%val = OpBitcast %u %value
%offset = OpLoad %i %a
%low = OpBitwiseAnd %i %offset %three
%shift = OpShiftLeftLogical %i %low %three
%pos = OpBitcast %u %shift
%new = OpBitFieldInsert %u %ubase %val %pos %bits
%seen = OpAtomicCompareExchange %u %dest %device %nil %nil %new %compare
OpStore %prev %seen
%have = OpLoad %u %prev
%observed = OpBitcast %i %have
%expected = OpLoad %i %old
%different = OpINotEqual %bool %observed %expected
%success = OpLogicalNot %bool %different
OpStore %done %success
%ok = OpLoad %bool %done
OpSelectionMerge %more None
OpBranchConditional %ok %exit %more
%exit = OpLabel
OpBranch %out
%more = OpLabel
%r = OpLoad %u %prev
%next = OpBitcast %i %r
OpStore %old %next
OpBranch %again
%again = OpLabel
OpBranchConditional %yes %header %out
%out = OpLabel
OpStore %done %no
OpReturn
OpFunctionEnd
"""
HARNESS = r'''
#include "spv_gs_u16.h"
#include <stdio.h>
int main(int argc, char **argv) {
    uint32_t w[8192], *out = NULL;
    if (argc != 3) return 1;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 1;
    size_t n = fread(w, 4, 8192, in);
    fclose(in);
    size_t k = spv_gs_u16(w, n, &out);
    if (!k) return 0;
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(out, 4, k, f) != k) return 1;
    free(out);
    return fclose(f) != 0;
}
'''

@unittest.skipUnless(all(shutil.which(t) for t in ('cc','spirv-as','spirv-val','spirv-dis')), 'requires C and SPIR-V tools')
class Halfword(unittest.TestCase):
    def test_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'run.c').write_text(HARNESS)
            subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-I', ROOT/'nxnative/dm/android',
                            d/'run.c', '-o', d/'run'], check=True)
            def try_module(src):
                subprocess.run(['spirv-as','--target-env','vulkan1.1','-o',d/'in.spv','-'],
                               input=src.encode(),check=True)
                subprocess.run(['spirv-val','--target-env','vulkan1.1',d/'in.spv'],check=True)
                (d/'out.spv').unlink(missing_ok=True)
                subprocess.run([d/'run',d/'in.spv',d/'out.spv'],check=True)
                return (d/'out.spv').exists()

            self.assertTrue(try_module(MODULE))
            subprocess.run(['spirv-val','--target-env','vulkan1.1',d/'out.spv'],check=True)
            asm = subprocess.check_output(['spirv-dis',d/'out.spv'],text=True)
            self.assertIn('StorageBuffer16BitAccess',asm)
            self.assertIn('OpUConvert %ushort',asm)
            self.assertIn('OpAtomicCompareExchange',asm)
            self.assertEqual(asm.count('Binding 7'),2)
            self.assertEqual(asm.count('DescriptorSet 2'),2)
            for before,after in [
                ('ArrayStride 4','ArrayStride 8'),
                ('0 Offset 0','0 Offset 4'),
                ('%block 0 Offset 0','%block 0 Offset 0\nOpMemberDecorate %block 0 Coherent'),
                ('OpConstant %u 16','OpConstant %u 8'),
                ('%new %compare','%compare %new'),
                ('%observed %expected','%expected %expected'),
                ('%low %three','%low %two'),
                ('%device %nil %nil\n','%device %nil %device\n'),
                ('OpStore %old %next','OpStore %old %init'),
                ('OpBranchConditional %yes','OpBranchConditional %no'),
                ('OpStore %addr %two','%extra = OpAccessChain %ptr %buf %zero %zero\nOpStore %addr %two'),
            ]:
                with self.subTest(change=before):
                    self.assertFalse(try_module(MODULE.replace(before,after)))
