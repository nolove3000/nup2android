#!/usr/bin/env python3
# Android shader build: a game's Switch shaders (the package directory shader_split.py writes) → Vulkan SPIR-V + replay reflection, packed into one bundle.
# The same translator as the Apple chain (dm/gfx/tools/dmsh_xlate_bin, Ryujinx's translator with TargetApi.Vulkan) and the same jobs as dmsh_build.py
# (control section / code area / c1 split, the VertexA + VertexB merge, the profile's answer table), but no MSL: Vulkan takes the SPIR-V as it is.
# Geometry shaders are translated as Vulkan geometry shaders (the Apple chain emulates them in compute kernels).
#   DM_GAME=<id> shader_vk.py <package dir> <out bundle> [--jobs N] [--keys k1,k2] [--xlate <dmsh_xlate.dll>] [--capture <dir>] [--zstd <level>]
# --capture: shaders whose code no game file holds, saved on the device by the Vulkan backend (gfx_vk_shader.c vk_shader_missing: <key>.bin = "DMSC", u32 control length, u32 code length,
#   control section, code area), translated beside the package's; a file whose content does not hash to its name, or whose key the package has, is left out
# Bundle (read by the Vulkan backend, dm/android/gfx_vk_shader.c): dmsv.py has the format and writes it. Each shader's SPIR-V and its binary reflection (refl_bin, below);
#   version 2, the SPIR-V of each module zstd-compressed (--zstd, default dmsv.LEVEL; 0 or a Python without zstd: version 1, uncompressed).
# Switch 2 (NVN2) shaders: a record whose control section is NVN2's (magic 0x98761234, version 0xc9; dmsh_ampere.py) holds Ampere code, which the translator decodes natively
#   (job arch sm86, the job dmsh_build.py job_for builds): the instructions are control +0x38 bytes of the code area (a 0x80-byte SPH first in the graphics stages, none in compute),
#   the c1 segment lies between control +0x40 and +0x44, a compute shader's per-shader c[0] layout comes from the control section (job nvn2_cs: the translator maps its push constants
#   to c[24], its uniform and storage entries to NVN's compute tables at c0 0x210 / 0x310 and its handles to c[2], so the reflection reads as a Switch 1 shader's), and its thread
#   group is at control +0x58 (+0x64 shared memory). A task (control +0x56 = 6) or mesh (7) shader is translated as a compute kernel with its stage memory in shared memory (job
#   stage_memory, dmsh_meshstage.py), then wrapped for the backend's emulation of mesh shading without VK_EXT_mesh_shader (shader_meshwrap.py: the stage memory filled from and copied to
#   storage buffers the wrapper adds, named dm_mesh_*, binding kinds mesh_*); the bundle keeps it under stage 6 / 7 with shader_meshwrap.facts in its header words, and a pass-through
#   vertex shader per mesh shader under shader_meshwrap.mesh_vs_key (stage 0), which the backend draws the mesh kernel's vertices with (gfx_vk_exec.c mesh_draw).
#   NVN's VertexA + VertexB merge, transform feedback (+0x6dc) and early fragment tests (+0x718) are NVN control fields, read on the Switch 1 path only. The bundle format is unchanged.
# Padded waves (android_pad_wave 32 in game.tsv): compute kernels of LocalSize 32xNx1 that use subgroup operations are padded to 64xNx1 (shader_padwave.py: the upper 32 lanes
#   mirror the lower ones, their side effects predicated off), for the Adreno 830 driver, whose compiler fails a 32-lane workgroup with wave-wide operations (Ocarina of Time's
#   NDVE movie-enhancement kernels: VK_ERROR_UNKNOWN or std::bad_alloc from vkCreateComputePipelines). Off by default: other games' bundles are unchanged.
# Raw global memory (dm/gfx/nvn/dmsh_abi.h DMSH_KIND_GMEM_MAP / DMSH_KIND_GMEM_LOG): a load or store at an address the shader read from memory, which the translator could tie to no
#   storage buffer (Ryujinx GlobalToStorage.TryGenerateRawStorageOp), goes through the host's memory pool table, a storage buffer the translator reserves under the sentinel constant
#   buffer slot 0xff (DMSH_GMEM_MAP_CB_SLOT) at offset 0, and its write log at offset DMSH_GMEM_LOG_CB_OFFSET (1). They are binding kinds gmem_map (17) and gmem_log (18) here, as
#   dmsh_build.py classifies them for Metal; the Vulkan backend builds the table from its pools (gfx_vk_core.c vk_gmem_map) and hands each set a cleared log (gfx_vk_exec.c stage_set).
#   Before that they were read as sbuf_ubo of uniform slot 0xff - 3 and bound to zeros: Donkey Kong Bananza's terrain (gsys vertex shader c9a56f796ea4a4cd) wrote its draw records nowhere.
# Per-vertex fragment inputs (Ampere LDTRAM: Nintendo Switch 2 Welcome Tour's 27 wireframe pixel shaders read an input at each of the triangle's vertices): job per_vertex (PER_VERTEX
#   below) picks their form. "khr": one PerVertexKHR array, VK_KHR_fragment_shader_barycentric from the device. "gs" (the default: the Odin 3's stock Adreno 830 driver has no
#   barycentrics): three flat inputs per attribute (the attribute's own location for vertex 0, free locations above the shader's inputs for 1 and 2; the translator's reflection
#   per_vertex_gs) and a pass-through geometry shader this script generates for each such fragment shader (shader_pvgs.py), in the bundle under shader_pvgs.pv_gs_key(fragment key),
#   stage 2, for triangles, and under gs_variant_key of that for the other input primitives as a game's own geometry shaders are. The backend puts it between the vertex and
#   fragment stages of a draw whose program has no geometry shader of its own (gfx_vk_exec.c bind_program); a program with one keeps its own, and those pixel shaders' per-vertex
#   inputs then go unwritten (noted once there).
import argparse, collections, concurrent.futures as cf, hashlib, json, os, re, struct, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent / 'gfx/tools'
sys.path[:0] = [str(TOOLS), str(HERE)]
import dmsh_facts, dmsh_chain, dmsv, shader_products   # noqa: E402  (DM_GAME picks the profile)
import dmsh_abi as abi              # noqa: E402  the shader library ABI (dm/gfx/nvn/dmsh_abi.h): the raw global memory slot
import dmsh_ampere, dmsh_meshstage    # noqa: E402  NVN2 (Switch 2) control sections and task / mesh stage memory, the Mac chain's own modules (backend-neutral)
import shader_pvgs                    # noqa: E402  the pass-through geometry shader of a fragment shader with per-vertex inputs (per_vertex = gs)
import shader_meshwrap                # noqa: E402  task / mesh kernels wrapped for the compute emulation, and their pass-through vertex shaders
import shader_padwave                 # noqa: E402  32-lane compute workgroups padded to 64 lanes for a 64-lane-wave GPU (android_pad_wave)
import shader_cspack                  # noqa: E402  two 32-lane compute workgroups without barriers in one 64-lane workgroup (android_cs_pack)
from shader_split import glslc_stage   # the package reader also recognizes headerless compute code

ap = argparse.ArgumentParser()
ap.add_argument('pkg'); ap.add_argument('out')
ap.add_argument('--jobs', type=int, default=os.cpu_count() or 8)
ap.add_argument('--keys', default='')
ap.add_argument('--dotnet', default=os.environ.get('DOTNET', 'dotnet'))
ap.add_argument('--report', help='write the expected and omitted shader inventory as JSON')
ap.add_argument('--capture', help='a folder of shaders captured at run time on the device (<key>.bin)')
ap.add_argument('--depth-remap', action='store_true', help='convert GL clip depth from [-w, w] to [0, w] in the shaders')
ap.add_argument('--zstd', type=int, default=dmsv.LEVEL, help=f'zstd level of the SPIR-V in the bundle (default {dmsv.LEVEL}); 0: version 1, uncompressed')
ap.add_argument('--xlate', help="the translator (dmsh_xlate.dll) to run (default: the iOS chain's dm/gfx/tools/dmsh_xlate_bin; the porter builds one from the in-repo source)")
a = ap.parse_args()

GAME = dmsh_chain.load_game()
FACTS = dmsh_facts.load()
MAP = str(GAME.table('shader_map.tsv'))
XLATE_DLL = a.xlate or str(TOOLS / 'dmsh_xlate_bin/dmsh_xlate.dll')
STAGES = {'vs': 0, 'ps': 1, 'gs': 2, 'hs': 3, 'ds': 4, 'cs': 5, 'ts': 6, 'ms': 7}   # NVN stage numbers; 6 / 7: NVN2's task and mesh stages (control +0x56), translated as compute kernels
NVN2_LOCAL, NVN2_SHARED = 0x58, 0x64   # an NVN2 compute shader's thread group and shared memory bytes in its control section (shader_split.py writes the same into shader_facts.tsv)
# Storage buffers are bound from a 256-byte boundary below their address (gfx_vk_exec.c SB_ALIGN, the same number): Vulkan's largest minStorageBufferOffsetAlignment, so a multiple of
# every device's; the translator offsets every storage access by the address's distance from that boundary (Program.cs QueryHostStorageBufferOffsetAlignment)
SB_ALIGN = 256
# Maxwell's warps are 32 lanes; Adreno runs 64 or 128 (a wave's size is the driver's choice per pipeline). Translated for a group above 32 (Program.cs QueryHostSubgroupSize),
# the translator emulates 32-lane warps inside it: lane id & 31, the ballot word of the lane's own 32, shuffles inside its 32, votes by ballot. Its 128 path picks the word by
# lane id >> 5, so it holds for 64 too. At 32 the warp code read only the first 32 lanes' ballot (Tears of the Kingdom: 32 shaders vote, ballot or shuffle)
# uniform_bounds False in every job: the translator's bounded uniform reads (nxnative 26062f9ec) take slot sizes from bank 25, which drv_segment fills with c2 handles here
SUBGROUP = int(GAME.get("android_subgroup_size", "128"))
# android_pad_wave 32 (game.tsv): compute kernels of LocalSize 32xNx1 that use subgroup operations are padded to 64xNx1 (shader_padwave.py; see the header). Ocarina of Time's
# NDVE kernels: Qualcomm's 512.800.72 compiler returns VK_ERROR_UNKNOWN (or throws std::bad_alloc) for them at 32 lanes and compiles the same code at 64. 0 (the default): off
PAD_WAVE = int(GAME.get('android_pad_wave', '0'), 0)
# android_cs_pack 1 (game.tsv; DMSH_CS_PACK=0/1 overrides it at port time): compute kernels of LocalSize 32 1 1 without barriers or shared memory run two of the game's
# workgroups in one 64-lane workgroup (shader_cspack.py; the dispatch is the game's own, the halves past it return at once). 0 (the default): as translated
IS_SWITCH2 = GAME.id.upper().startswith('0400')
CS_PACK = int(os.environ.get('DMSH_CS_PACK') or GAME.get('android_cs_pack', '1' if IS_SWITCH2 else '0'), 0)
# DMSH_MESH_FW=0 (port time): no firmware form of the mesh kernels (shader_meshwrap.wrap fw=True: nx2android's Turnip draws them through the Adreno 830's firmware mesh path)
MESH_FW = os.environ.get('DMSH_MESH_FW', '1') != '0'
if PAD_WAVE not in (0, 32): sys.exit(f'android_pad_wave {PAD_WAVE}: 32 (padded to 64) or 0')
# Exact HMMA operand exchange without shared-memory barriers. Explicit per-job
# selection preserves Metal's native matrix rewrite; opt-in until device A/B completes.
HMMA_SHUFFLE = os.environ.get('DMSH_HMMA_SHUFFLE', '0') == '1'
# android_warp_native clustered (game.tsv; DMSH_WARP_NATIVE=0/1 overrides it at port time): warp operations in the device's own subgroup forms (Program.cs
# QueryHostUseWarpNative). A warp reduction (Ampere REDUX) is one OpGroupNonUniform<op> ClusteredReduce of cluster size 32 instead of a ballot and 32 shuffles, and
# a shuffle from an immediate lane (SHFL.IDX, immediate mask without segment bits) is an OpGroupNonUniformBroadcast of that lane per warp of the wave, picked by
# lane id >> 5, instead of an OpGroupNonUniformShuffle. MATCH.ALL (do the warp's lanes agree) is a UMin and a UMax reduction a word, and MATCH.ANY takes its 32
# lanes from broadcasts (one kernel of Ocarina of Time, four MATCH.ALL: 7,700 instructions and 130 loops in Turnip's code as shuffles, 1,254 and 2 so, with 12
# registers for 41 and so 16 waves a core for 4). Turnip compiles every shuffle with a non-uniform index (lane | the caller's warp) into a loop over the wave's
# warps, a broadcast into one branch. Ocarina of Time's culling kernels do both all the time (264 compute, 10 task and 88 mesh kernels of its bundle shuffle; the
# largest reads a named lane 132 times and reduces 3 times: 288 loops in Turnip's code without this). Needs the arithmetic and clustered subgroup classes from the
# device: Turnip has both (ops 0x6ff on the Adreno 830), Qualcomm's 512.800 driver has no clustered class (0x2bf), where such a module falls to subgroups of one
# invocation (gfx_vk_subgroup.c). So only for a port that packs Turnip
WARP_NATIVE = os.environ.get('DMSH_WARP_NATIVE', '1' if GAME.get('android_warp_native', 'clustered' if IS_SWITCH2 else 'off') == 'clustered' else '0') == '1'
if GAME.get('android_warp_native', 'off') not in ('off', 'clustered'): sys.exit(f"android_warp_native {GAME.get('android_warp_native')}: clustered or off")
# android_ast_propagate off (game.tsv; DMSH_AST_PROPAGATE=0/1 overrides it at port time): the translator's AST optimizer does not move single-use expressions to
# their uses (Program.cs QueryHostPropagateExpressions). Mesa copy-propagates and schedules anyway; moved, an expression keeps its operands alive to its use.
# Ocarina of Time's grass mesh kernel eb021183bf9b0092 (NVIDIA: 128 registers): live words at its peak 260 -> 130, Turnip's spills 144 -> 0. Every stage: the host's pool read marks
# (gfx_vk_shader.c spv_pool_mark) follow the clamp through the temporary the translator then stores it in; before that, every texture counted as read and the
# pool tables were rewritten whole (6-8 ms of replay CPU a frame in Ocarina of Time)
AST_PROPAGATE = os.environ.get('DMSH_AST_PROPAGATE', '0' if GAME.get('android_ast_propagate', 'off' if IS_SWITCH2 else 'on') == 'off' else '1') == '1'
if GAME.get('android_ast_propagate', 'on') not in ('on', 'off'): sys.exit(f"android_ast_propagate {GAME.get('android_ast_propagate')}: on or off")
# android_sb_fold on (game.tsv; DMSH_SB_FOLD=0/1 overrides it at port time; off by default): a storage buffer access made inline from a global address x + k (k a
# multiple of 4) takes the word index ((x - base) >> 2) + k / 4 (IGpuAccessor.QueryHostStorageWordFold), the same word as before for any access inside a buffer
# under 2 GiB. The words the guest reads off one pointer then share one index and Mesa merges them into vector loads with immediate offsets (Turnip isam.v):
# Ocarina of Time's material pixel shaders read a light record in their light loop as 18 single words, each with its own add and shift. The job carries the
# key only when on, so the jobs (and the translation cache) are the same as before when off
SB_FOLD = os.environ.get('DMSH_SB_FOLD', '1' if GAME.get('android_sb_fold', 'off') == 'on' else '0') == '1'
if GAME.get('android_sb_fold', 'off') not in ('on', 'off'): sys.exit(f"android_sb_fold {GAME.get('android_sb_fold')}: on or off")

# Adreno rounds a gather coordinate that sits on a texel edge the other way from Maxwell, so a gather can pick the wrong 2x2 texels. Eden moves gather coordinates
# 1/512 texel on Qualcomm and Turnip (#4565, TotK's large dark squares); Ryujinx's TexturePass does the same with 8 bits (Program.cs QueryHostGatherBiasPrecision).
# Tears of the Kingdom on the Adreno 830 drew dark boxes of whole 16x16 tiles in its tiled lighting (607 shaders gather, 38 of them compute): in 2 of 12 camera
# steps at the Great Sky Island pond and every frame at the Temple of Time's stone circle; with the bias, 0 in 24
GATHER_BIAS = 8
# DMSH_RECORD_ARRAYS=0 (port time): handle arrays read by record keep the byte-offset form (BindlessToArray.RecordWindows; the host's tables then reach only the first records)
RECORD_ARRAYS = os.environ.get('DMSH_RECORD_ARRAYS', '1') == '1'
# android_record_window <slot> <record shift> <lowest offset> <highest offset> (game.tsv): the game's window of handles read by record, which every shader whose own
# window lies in it takes (BindlessToArray.RecordWindows), so all of them share one texture table layout on the host
RECORD_WINDOW = [int(x, 0) for x in GAME.get('android_record_window', '').split()] or None
if RECORD_WINDOW and len(RECORD_WINDOW) != 4: sys.exit(f"android_record_window {GAME.get('android_record_window')}: slot, record shift, lowest and highest handle offset")
# How a fragment input read per vertex (Ampere LDTRAM) is declared (see the header): DM_PER_VERTEX, else the profile's android_per_vertex, else gs. "khr" needs
# VK_KHR_fragment_shader_barycentric from the device (Turnip has it; Qualcomm's 512.800 driver does not)
PER_VERTEX = os.environ.get('DM_PER_VERTEX') or GAME.get('android_per_vertex', 'gs')
if PER_VERTEX not in ('gs', 'khr'): sys.exit(f'per_vertex {PER_VERTEX!r}: gs or khr')

def records(d):
    r = [m.start() for m in re.finditer(b'BTCDBTCD', d)]
    return [d[x:(r[k + 1] if k + 1 < len(r) else len(d))] for k, x in enumerate(r)]

def captured(d):
    """The run-time captures in folder d (--capture): {key: (stage, record in the package's form)}"""
    out = {}
    for nm in sorted(os.listdir(d)) if d and os.path.isdir(d) else []:
        if not re.fullmatch(r'[0-9a-f]{16}\.bin', nm): continue
        b = open(os.path.join(d, nm), 'rb').read()
        if len(b) < 12 or b[:4] != b'DMSC': print(f'[RED] capture {nm}: not a captured shader', flush=True); continue
        nctl, ncode = struct.unpack_from('<2I', b, 4); ctl, code = b[12:12 + nctl], b[12 + nctl:12 + nctl + ncode]
        if len(code) != ncode or len(ctl) != nctl or ctl[:4] != bytes.fromhex('34127698'): print(f'[RED] capture {nm}: truncated', flush=True); continue
        if hashlib.sha256(ctl + code).hexdigest()[:16] != nm[:16]: print(f'[RED] capture {nm}: its content does not hash to its name', flush=True); continue
        st = glslc_stage(ctl, code)
        if not st: print(f'[RED] capture {nm}: cannot determine its shader stage', flush=True); continue
        rec = bytearray(b'BTCDBTCD' + bytes(0x30)); struct.pack_into('<2I', rec, 0x28, len(ctl), len(code)); rec += code + ctl
        if rec.find(bytes.fromhex('34127698')) != 0x38 + len(code): print(f'[RED] capture {nm}: the control magic appears in its code area', flush=True); continue   # job_for splits there
        out[nm[:16]] = (st, bytes(rec))
    return out

def vertex_ab(key, code, ctl):   # dmsh_build.py vertex_ab: a VertexA + VertexB program merged as Ryujinx does
    if len(code) < 0x80 or len(ctl) < 0x760 or code[:4] != bytes.fromhex('78563412'): return None
    w0 = struct.unpack_from('<I', code, 0x30)[0]
    if w0 & 0x1f != 1 or (w0 >> 10) & 0xf != 0: return None
    a_sph, a_len, _, b_sph, b_len, _ = struct.unpack_from('<6I', ctl, 0x748)
    if not any((a_sph, a_len, b_sph, b_len)): return None
    bw0 = struct.unpack_from('<I', code, b_sph)[0] if 0x80 <= b_sph <= len(code) - 0x50 else 0
    if a_sph != 0x30 or b_sph != struct.unpack_from('<I', ctl, 0x700)[0] + 0x30 or bw0 & 0x1f != 1 or (bw0 >> 10) & 0xf != 1 or (a_len - 0x50) % 32 or (b_len - 0x50) % 32 or b_sph + b_len > len(code):
        return None
    sa, sb = list(struct.unpack_from('<20I', code, a_sph)), list(struct.unpack_from('<20I', code, b_sph))
    sph = [sb[0] | sa[0] & ~(0xf << 10)] + [max(sa[i] & 0xffffff, sb[i] & 0xffffff) | sb[i] & ~0xffffff for i in (1, 2, 3)] + [sb[4]] + [sa[i] | sb[i] for i in range(5, 20)]
    av = bytearray(code[a_sph + 0x50:a_sph + a_len]); b = code[b_sph + 0x50:b_sph + b_len]
    for o in range(0, len(av), 8):
        if o % 32 == 0: continue
        ins = struct.unpack_from('<Q', av, o)[0]
        if ins >> 52 == 0xe30 and ins & 0x1f == 0xf: struct.pack_into('<Q', av, o, 0xe24 << 52 | ((len(av) - (o + 8)) & 0xffffff) << 20 | ins & 0xfffff)
    return code[:0x30] + struct.pack('<20I', *sph) + bytes(av) + b, code[b_sph + b_len:]

def xfb_layout(key, ctl):
    """A vertex shader's transform feedback as its control section declares it (where the NVN driver reads it; dmsh_build.py tf_layout reads the one-output form): +0x6dc u16 stride of
    each buffer, +0x6e8 u8 number of outputs it captures, +0xdc + 0x80 b those outputs (0x20 + n = generic output n), +0x4dc + 0x80 b their component counts (u8 each); the outputs
    follow each other in the buffer (up to 9 outputs interleaved in one buffer, stride 144, in the game it was found with). → the translator's job "xfb": per buffer None or
    {stride, words}, words = the output word at each 4-byte position (Maxwell's numbering, 0x20 + 4 n + component); None without feedback or in a form not known"""
    strides = struct.unpack_from('<4H', ctl, 0x6dc)
    if not any(strides): return None
    out = []
    for b in range(4):
        if not strides[b]: out.append(None); continue
        n = ctl[0x6e8 + b]; outs, comps = ctl[0xdc + 0x80 * b:0xdc + 0x80 * b + n], ctl[0x4dc + 0x80 * b:0x4dc + 0x80 * b + n]
        words = [0x20 + 4 * (o - 0x20) + c for o, k in zip(outs, comps) for c in range(k)]
        if not n or any(not 0x20 <= o < 0x40 for o in outs) or any(not 1 <= k <= 4 for k in comps) or 4 * len(words) != strides[b]:
            print(f'[RED] {key}: transform feedback buffer {b} in a form not known (stride {strides[b]}, outputs {list(outs)}, components {list(comps)}): translated without capture', flush=True)
            return None
        out.append({'stride': strides[b], 'words': words})
    return out

def gs_variant_key(key, t):   # the bundle key of a geometry shader translated for input primitive t (0 points, 1 lines, 2 lines with adjacency, 4 triangles with adjacency)
    return key ^ ((t + 1) * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)

def job_common(key, stage, cp, c1, **extra):   # the job every shader gets (the translation options are the Android chain's; see dmsh_xlate/Program.cs), then the per-shader facts
    return {'key': key, 'stage': stage, 'code': cp, 'tex': {}, 'img': {}, 'attr': {}, 'fout': {}, 'c1': c1.hex(), 'debug': False, 'uniform_bounds': False, 'reduced': True, 'sb_align': SB_ALIGN, 'subgroup': SUBGROUP, 'hmma_shuffle': HMMA_SHUFFLE, 'warp_native': WARP_NATIVE, 'ast_propagate': AST_PROPAGATE, 'record_arrays': RECORD_ARRAYS, **({'record_window': RECORD_WINDOW} if RECORD_WINDOW else {}), 'gather_bias': GATHER_BIAS, 'gs_passthrough': False, **({'sb_fold': True} if SB_FOLD else {}), **extra}

nvn2_notes = collections.Counter()
mesh_jobs = {}   # key → (dmsh_meshstage.info, its stage memory layout, its bytes) of a task or mesh shader, for shader_meshwrap after the translation
def nvn2_job(key, stage, rec, ci, w):
    """dmsh_build.py job_for's NVN2 (Switch 2) branch: the record's control section is NVN2's (dmsh_ampere.is_nvn2). The code area holds Ampere code, control +0x38 bytes of it (the
    0x80-byte SPH included in the graphics stages; compute has no header), and the shader's c1 segment between control +0x40 and +0x44 (dmsh_ampere.c1_segment); the translator's Ampere
    frontend reads it (job arch sm86). Compute lays out its driver constants in c[0] per shader, which the control section counts: +0xa9 push constant words, +0xb1 uniform buffer
    entries, +0xb2 storage buffer entries, +0xb3 texture handles, +0xb4 separate textures, +0xb5 separate samplers (images follow), +0xba the total bytes (job nvn2_cs, in the order
    Program.cs QueryAmpereComputeC0Layout takes: the translator maps each range onto NVN's fixed tables, InstEmitAmpere.cs AMapC0); its thread group is at +0x58 and its shared memory
    bytes at +0x64 (what shader_split.py writes into shader_facts.tsv; read here too for run-time captures, which have no row). A task (+0x56 = 6) or mesh (7) shader is translated as a
    compute kernel with its SPH taken off and its stage memory in shared memory (dmsh_meshstage.info / memory → job stage_memory, local = its threads, shared = the memory's bytes); one
    whose instructions use shared memory of their own would lie over that memory and is noted. NVN's fields (VertexA / B, transform feedback, early fragment tests) are not in an NVN2 section"""
    ctl, area = rec[ci:], rec[0x38:ci]
    c1 = dmsh_ampere.c1_segment(ctl, area)
    code = area[:dmsh_ampere.inst_len(ctl)]
    extra, facts = {'arch': 'sm86'}, True
    if stage == 'ps': extra['per_vertex'] = PER_VERTEX   # only LDTRAM, an Ampere pixel shader's instruction, reads it: every other shader's translation is unchanged by it
    if stage == 'cs':
        extra['nvn2_cs'] = [ctl[0xb1], ctl[0xb2], ctl[0xb3], struct.unpack_from('<H', ctl, 0xba)[0], ctl[0xa9] * 4, ctl[0xb4], ctl[0xb5]]
        x, y, z = struct.unpack_from('<3I', ctl, NVN2_LOCAL); shared = struct.unpack_from('<I', ctl, NVN2_SHARED)[0]
        extra.update(local=[x, y, z], shared=(shared + 15) // 16 * 16)
    elif stage in ('ts', 'ms'):
        mesh = dmsh_meshstage.info(ctl, area)
        lay, size = dmsh_meshstage.memory(mesh)
        if dmsh_meshstage.own_shared(code[0x80:]): nvn2_notes[f'{stage}: shared memory of its own lies over the stage memory'] += 1
        extra.update(stage_memory=lay, local=[mesh['threads'], 1, 1], shared=size); code = code[0x80:]; stage = 'cs'; facts = False   # its threads and memory come from its control section
        mesh_jobs[key] = (mesh, lay, size)
    cp = os.path.join(w, key + '.bin'); open(cp, 'wb').write(code)
    j = job_common(key, stage, cp, c1, **extra)
    if not facts: return j, c1
    if key in FACTS: j.update(FACTS[key])
    else: j['no_facts'] = True
    return j, c1

def job_for(key, stage, rec, w):   # dmsh_build.py job_for; transform feedback is captured natively (xfb_layout), from the vertex or the geometry stage
    ci = rec.find(bytes.fromhex('34127698')); code = rec[0x38:ci]
    if dmsh_ampere.is_nvn2(rec[ci:]): return nvn2_job(key, stage, rec, ci, w)   # Switch 2: Ampere code, its own control layout; the NVN path below is unchanged
    c1o, c1t = struct.unpack_from('<2I', rec, ci + 0x700)
    c1 = rec[0x38 + c1o:0x38 + c1t]
    ab = vertex_ab(key, code, rec[ci:]) if stage == 'vs' else None
    if ab: code, c1 = ab
    if stage != 'cs': code = code[0x30:]
    elif code[:4] == bytes.fromhex('79563412'): code = code[0x100:]
    cp = os.path.join(w, key + '.bin'); open(cp, 'wb').write(code)
    xfb = xfb_layout(key, rec[ci:]) if stage in ('vs', 'gs') else None   # a geometry shader captures what it emits (Xenoblade Chronicles 3's particle update, 293ecebc0136519b)
    j = {'key': key, 'stage': stage, 'code': cp, 'tex': {}, 'img': {}, 'attr': {}, 'fout': {}, 'c1': c1.hex(), 'debug': False, 'uniform_bounds': False, 'reduced': True, 'sb_align': SB_ALIGN, 'subgroup': SUBGROUP, 'hmma_shuffle': HMMA_SHUFFLE, 'warp_native': WARP_NATIVE, 'ast_propagate': AST_PROPAGATE, 'record_arrays': RECORD_ARRAYS, **({'record_window': RECORD_WINDOW} if RECORD_WINDOW else {}), 'gather_bias': GATHER_BIAS, 'gs_passthrough': False, **({'sb_fold': True} if SB_FOLD else {}), 'draw_parameters': True, **({'xfb': xfb} if xfb else {})}
    if stage == 'cs':   # Runtime captures have no facts-table row; their control section still declares the workgroup.
        x, y, z, shared = struct.unpack_from('<4I', rec, ci + 0x748)
        j.update(local=[x, y, z], shared=(shared + 15) // 16 * 16)
    # GLSLC marks a fragment shader declared layout(early_fragment_tests) at control +0x718 (bit 0); NVN then sets the 3D engine's FORCE_EARLY_FRAGMENT_TESTS, which
    # the code area does not carry. Monster Hunter Rise's occlusion culling draws boxes over a 128x64 depth and stores a flag per visible box: tested after the shader,
    # every box's fragments ran and flagged it (15 ms a frame in Kamura village on Adreno 650)
    if stage == 'ps' and len(rec) >= ci + 0x71c and struct.unpack_from('<I', rec, ci + 0x718)[0] & 1: j['early_fragment_tests'] = True
    if key in FACTS: j.update(FACTS[key])
    else: j['no_facts'] = True
    return j, c1

# ---- SPIR-V reflection: descriptor bindings with the translator's names, decoded as dmsh_build.py reflect decodes the MSL names ----
OP_NAME, OP_DECORATE, OP_VARIABLE, OP_TYPE_POINTER, OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_IMAGE, OP_TYPE_SAMPLED_IMAGE, OP_TYPE_SAMPLER, OP_TYPE_STRUCT, OP_CONSTANT, OP_EXECUTION_MODE = 5, 71, 59, 32, 28, 29, 25, 27, 26, 30, 43, 16
DEC_BINDING, DEC_SET, DEC_BLOCK, DEC_BUFFER_BLOCK, DEC_NONWRITABLE = 33, 34, 2, 3, 24
SC_UNIFORM_CONSTANT, SC_UNIFORM, SC_STORAGE_BUFFER = 0, 2, 12
def spirv_bindings(spv):
    w = struct.unpack(f'<{len(spv) // 4}I', spv)
    names, deco, types, consts, vars_ = {}, collections.defaultdict(dict), {}, {}, []
    i = 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff; ins = w[i:i + n]
        if op == OP_NAME: names[ins[1]] = bytes(struct.pack(f'<{n - 2}I', *ins[2:])).split(b'\0')[0].decode()
        elif op == OP_DECORATE: deco[ins[1]][ins[2]] = ins[3] if n > 3 else 1
        elif op in (OP_TYPE_POINTER,): types[ins[1]] = ('ptr', ins[2], ins[3])
        elif op == OP_TYPE_ARRAY: types[ins[1]] = ('array', ins[2], ins[3])
        elif op == OP_TYPE_RUNTIME_ARRAY: types[ins[1]] = ('rarray', ins[2])
        elif op == OP_TYPE_IMAGE: types[ins[1]] = ('image', ins[3], ins[7], ins[5], ins[6], ins[8])   # dim, sampled (1 sampled, 2 storage), arrayed, multisampled, image format
        elif op == OP_TYPE_SAMPLED_IMAGE: types[ins[1]] = ('sampled', ins[2])
        elif op == OP_TYPE_SAMPLER: types[ins[1]] = ('sampler',)
        elif op == OP_TYPE_STRUCT: types[ins[1]] = ('struct',)
        elif op == OP_CONSTANT and n == 4: consts[ins[2]] = ins[3]
        elif op == OP_VARIABLE: vars_.append((ins[2], ins[1], ins[3]))   # id, pointer type, storage class
        i += n
    out = []
    for vid, pt, sc in vars_:
        d = deco.get(vid, {})
        if DEC_BINDING not in d: continue
        t = types.get(types[pt][2]) if pt in types else None; tid = types[pt][2] if pt in types else None
        count = 1
        while t and t[0] in ('array', 'rarray'):
            count = consts.get(t[2], 1) if t[0] == 'array' else 0; tid = t[1]; t = types.get(tid)
        if sc == SC_UNIFORM: dt = 'ssbo' if deco.get(tid, {}).get(DEC_BUFFER_BLOCK) else 'ubo'
        elif sc == SC_STORAGE_BUFFER: dt = 'ssbo'
        elif t and t[0] == 'sampled': dt = 'tbuf' if types.get(t[1], ('',))[1:2] == (5,) else 'sampled'   # Dim 5 = Buffer: a uniform texel buffer
        elif t and t[0] == 'image': dt = 'storage_tbuf' if t[1] == 5 and t[2] == 2 else 'storage' if t[2] == 2 else 'tbuf' if t[1] == 5 else 'image'
        elif t and t[0] == 'sampler': dt = 'sampler'
        else: dt = '?'
        img = t if t and t[0] == 'image' else types.get(t[1]) if t and t[0] == 'sampled' else None
        out.append({'name': names.get(vid, ''), 'set': d.get(DEC_SET, 0), 'binding': d[DEC_BINDING], 'type': dt, 'count': count,
                    'dim': img[1] if img else None, 'arrayed': img[3] if img else 0, 'ms': img[4] if img else 0, 'fmt': img[5] if img else 0})
    local = None
    i = 5
    scalars = {}   # type id → ('f' | 'i' | 'u')
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff
        if op == OP_EXECUTION_MODE and w[i + 2] == 17: local = list(w[i + 3:i + 6])   # LocalSize
        elif op == 21: scalars[w[i + 1]] = 'i' if w[i + 3] else 'u'                  # OpTypeInt width signedness
        elif op == 22: scalars[w[i + 1]] = 'f'                                        # OpTypeFloat
        elif op == 23: scalars[w[i + 1]] = scalars.get(w[i + 2], 'f')                 # OpTypeVector: its component's kind
        i += n
    # the stage's interface: Input (1) / Output (3) variables with a Location → masks of all, signed integer and unsigned integer locations
    io = {1: [0, 0, 0], 3: [0, 0, 0]}
    for vid, pt, sc in vars_:
        if sc not in io or 30 not in deco.get(vid, {}): continue   # 30 = Location
        loc = deco[vid][30]
        if loc >= 32: continue
        t = types.get(pt); tid = t[2] if t else None
        while tid in types and types[tid][0] in ('array', 'rarray'): tid = types[tid][1]
        k = scalars.get(tid, 'f')
        io[sc][0] |= 1 << loc
        if k == 'i': io[sc][1] |= 1 << loc
        if k == 'u': io[sc][2] |= 1 << loc
    return out, local, io

# Handle decoding: as dmsh_build.py decode_tex / decode_ubo_tex / reflect (names: <stage>_t<type>_cb<slot>_<handle>, <stage>_c<n>, <stage>_s<n>, <stage>_i…)
TEX_BASE, IMG_BASE, IMG_SLOTS, SEPTEX_BASE, SEPTEX_SLOT0, SAMP_BASE = 0x20, 0x120, 8, 0x168, 128, 0x568
# each stage's storage buffer table in c0 (dmsh_abi.h DMSH_C0_SSBO_*; ts / ms: NVN2's task and mesh stages). The geometry stage's was missing here (the Mac chain's dmsh_build.py had it):
# a geometry shader's storage buffers got no slot and the backend bound zeros to them. Donkey Kong Bananza's culling geometry shader 5d537f7630ec3671 adds each terrain chunk's surviving
# triangles to its indirect draw record through storage buffer 0 (c0 0x410): with zeros bound the counts stayed 0 and the chunks' colour passes drew nothing (black floors, rooms in)
SSBO = {'vs': abi.C0_SSBO_VS, 'cs': abi.C0_SSBO_CS, 'gs': abi.C0_SSBO_GS, 'ps': abi.C0_SSBO_PS, 'ts': abi.C0_SSBO_TS, 'ms': abi.C0_SSBO_MS}
GMEM_MAP_CB_SLOT, GMEM_LOG_CB_OFFSET = abi.GMEM_MAP_CB_SLOT, abi.GMEM_LOG_CB_OFFSET   # dmsh_abi.h: the sentinel constant buffer slot of the raw global memory table, and the write log's offset under it (GlobalToStorage.GmemMapCbSlot / GmemLogCbOffset)
POOL_MIN = 33   # arrays at least this long named for the pools are pools (dmsh_build.py POOL_MIN): the vendored translator keeps 32-entry slot arrays (NvnSlotArrayLength)
def pool_array(b):
    """A texture pool array (a separate sampled image array indexed by texture ID) or a sampler pool array (see classify): the translator's pool fallback"""
    return b['count'] >= POOL_MIN and b['type'] in ('image', 'sampler') and re.fullmatch(r'[a-z]+_([ts])\w*_cb0_40000000', b['name']) is not None and (b['type'] == 'sampler') == (b['name'].split('_')[1] == 's')
def compact_bindings(spv, binds):
    """Renumber the module's Binding decorations densely, in the order of the old numbers, in the SPIR-V and the reflection together (the backend builds each stage's set layout from
    the reflection's numbers, so any numbering the two share works). Ryujinx numbers bindings as it declares them, an array taking count numbers: after a 2^20-entry texture pool
    array every later binding (the sampler pool, the constant buffers declared after) is past refl_bin's 16-bit field"""
    new = {o: i for i, o in enumerate(sorted({b['binding'] for b in binds}))}
    w = list(struct.unpack(f'<{len(spv) // 4}I', spv)); i = 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff
        if not n: raise ValueError('invalid SPIR-V instruction')
        if op == OP_DECORATE and n == 4 and w[i + 2] == DEC_BINDING and w[i + 3] in new: w[i + 3] = new[w[i + 3]]
        i += n
    for b in binds: b['binding'] = new[b['binding']]
    return struct.pack(f'<{len(w)}I', *w)
def classify(stage, b, res):
    nm = b['name']; e = dict(b)
    # Dynamic pool arrays use driver c2 slot indices (as the Metal backend).
    if GAME.get('android_dynamic_slots', 'off') == 'on' and b['type'] in ('image', 'sampler') and b['count'] == 32 and re.fullmatch(r'[a-z]+_[ts]\w*_cb0_40000000', nm):
        e.update(kind='texd' if b['type'] == 'image' else 'sampd'); return e
    # Texture and sampler pools: a handle the translator could trace to no constant-buffer word indexes the game's whole pools by the handle's IDs (the vendored BindlessElimination's
    # GenerateBindlessAccess: texture ID = bits 0-19 into <stage>_t<type>_cb0_40000000, a separate sampled image array of 2^20; sampler ID = bits 20-31 into <stage>_s_cb0_40000000, a
    # sampler array of 4096; Program.cs QueryTextureArrayLengthFromPool / QuerySamplerArrayLengthFromPool), as dmsh_build.py pool_arrays reads them for Metal. The Ocarina of Time's
    # gsys materials and lights read their 32-bit texture handles from records in storage buffers (c0's stage tables), at offsets computed per draw, vertex or light: 4,823 shaders.
    # The Vulkan backend binds the arrays from its texture and sampler ID tables in the shared set 0 (gfx_vk.h RK_TEXP / RK_SAMPP, gfx_vk_exec.c tbl_set), cut to DM_VK_POOL_N
    # entries. The 32-entry slot arrays (NvnSlotArrayLength: buffer textures and images) are the dynamic slots above or stay '?'
    if pool_array(b):
        e.update(kind='texp' if b['type'] == 'image' else 'sampp'); return e
    m = re.fullmatch(r'[a-z]+_c(\d+)', nm)
    if m:
        n = int(m.group(1))
        e.update(kind='cbuf', reg=n - 3) if 3 <= n <= 16 else e.update(kind='c1' if n == 1 else 'drvcb', bank=n); return e
    if nm == 'support_buffer': e.update(kind='support'); return e
    if nm.startswith('dm_mesh_'): e.update(kind=nm[3:] if nm[3:] in KIND else '?'); return e   # the mesh emulation's buffers (shader_meshwrap.py; gfx_vk_exec.c mesh_draw binds them)
    m = re.fullmatch(r'[a-z]+_s(\d+)', nm)
    if m:
        idx = int(m.group(1)); sb = sorted(res.get('sbufs', []), key=lambda x: x['binding'])
        s = sb[idx] if idx < len(sb) else None; off = s['cb_offset'] * 4 if s and s['cb_slot'] == 0 else None; base = SSBO.get(stage)
        e.update(kind='sbuf', rw=bool(s and s['flags'] & 1))   # Ryujinx BufferUsageFlags.Write = 1 << 0 (upstream nx2android #182; was & 2: every game storage buffer read-only)
        if s and s['cb_slot'] == GMEM_MAP_CB_SLOT:   # not a game buffer: the host's pool table for addresses traced to no storage buffer (offset 0), or the write log of those stores (dmsh_build.py does the same)
            if s['cb_offset'] == GMEM_LOG_CB_OFFSET: e.update(kind='gmem_log', rw=True)
            else: e.update(kind='gmem_map', rw=any(re.search(r'operation "(Store|Atomic\w*)" traced to no storage buffer', n) for n in res.get('notes', ())))   # rw: one of those accesses writes
        elif stage == 'cs' and off is not None and 0x210 <= off < 0x310 and (off - 0x210) % 16 == 0: e.update(kind='ubo_ptr', reg=(off - 0x210) // 16)
        elif s and s['cb_slot'] >= 3: e.update(kind='sbuf_ubo', reg=s['cb_slot'] - 3, off=s['cb_offset'] * 4)
        else: e['reg'] = (off - base) // 16 if off is not None and base is not None and 0 <= off - base < 0x100 and (off - base) % 16 == 0 else None
        return e
    # Textures and images, named by the translator <stage>_<t|i><type>_<cb<slots>|tcb>_<handle> (dmsh_build.py decode_tex / decode_ubo_tex): tcb = the driver's handle table c2;
    # cb<slots> = texture buffer slot in the low 16 bits, sampler buffer slot + 1 in the high 16 bits. Handle: word offsets o0 (bits 0-13), o1 (14-27), type (28-31):
    # 0 one combined handle (the sampler is the texture handle's high bits), 1 the sampler handle in another word, 3 a constant sampler ID in o1.
    # Vulkan binds each as a combined image sampler: 'tex' / 'tbuf' slots name the texture, samp_* where the sampler comes from.
    m = re.match(r'[a-z]+_([ti])\w*?_(?:cb(\d+)|tcb)_([0-9A-F]+)', nm)
    if m:
        kind = m.group(1); slots = int(m.group(2)) if m.group(2) else -1; h = int(m.group(3), 16)
        tb = (slots & 0xffff) if slots >= 0 else 2; sb = ((slots >> 16) - 1) if slots >= 0 and (slots >> 16) else tb
        o0, o1, ty = h & 0x3fff, (h >> 14) & 0x3fff, h >> 28
        if tb == 2:   # the driver's handle table c2
            def slot(word, base, cb_): return (word * 4 - base) // 8 if cb_ == 2 and word * 4 >= base and (word * 4 - base) % 8 == 0 else None
            words = [o0] + ([o1] if ty else [])
            if kind == 'i':
                e.update(kind='img', reg=next((slot(x, IMG_BASE, tb) for x in words if IMG_BASE <= x * 4 < IMG_BASE + 8 * IMG_SLOTS and slot(x, IMG_BASE, tb) is not None), None))
                if b['type'] == 'storage_tbuf': e['kind'] = 'img_tbuf'
                return e
            if b['count'] > 1 or b['count'] == 0:   # an array of c2 handles indexed at run time: element k = the handle at off + 8k
                e.update(kind='tex_c2a', off=o0 * 4 if ty == 0 else None); return e
            tw = [o0] if ty == 3 else words
            t = next((slot(x, TEX_BASE, tb) for x in tw if slot(x, TEX_BASE, tb) is not None and x * 4 < SEPTEX_BASE), None)
            if t is None: t = next((SEPTEX_SLOT0 + slot(x, SEPTEX_BASE, tb) for x in tw if slot(x, SEPTEX_BASE, tb) is not None and x * 4 < SAMP_BASE), None)
            e.update(kind='tbuf' if b['type'] == 'tbuf' else 'tex', reg=t)
            if ty == 3: e['samp_id'] = o1
            elif ty: e['samp'] = next((slot(x, SAMP_BASE, sb) for x in words if x * 4 >= SAMP_BASE and slot(x, SAMP_BASE, sb) is not None), None)
            else: e['samp_tex'] = True   # the sampler ID is in the same handle as the texture
            if t is not None and e['kind'] == 'tex' and t in set(res.get('fetch1d', ())): e['fetch1d'] = True
            return e
        if 3 <= tb <= 16 and ty == 5 and kind == 't' and b['type'] != 'tbuf' and not slots >> 16:   # handles read by record (BindlessToArray.RecordWindows): o0 the window's first word, o1 shift | handles << 4
            e.update(kind='tex_ubo', reg=tb - 3, off=o0 * 4, samp_tex=True, rec=(o1 & 15) | (o1 >> 4) << 16); return e
        if 3 <= tb <= 16 and ty in (0, 1, 3) and not (ty == 1 and not 3 <= sb <= 16):   # bindless: the handle is in the game's own uniform buffer
            e.update(kind=('img_ubo' if kind == 'i' else 'tbuf_ubo' if b['type'] == 'tbuf' else 'tex_ubo'), reg=tb - 3, off=o0 * 4)
            if ty == 3: e['samp_id'] = o1
            elif ty == 1: e['samp_ubo'] = [sb - 3, o1 * 4]
            # One combined handle: the sampler ID is in the same handle's high bits (gfx_vk_exec.c samp_for RS_TEX). Without a source the host bound its dummy sampler: DARK SOULS:
            # REMASTERED's scene shaders (SDK 4 GLSLC, fp_t_cb13_<word>) read every texture this way, and a pass trace showed "sampler 0: not registered (dummy)" for each of
            # them while the handles named samplers 0x101-0x105 (mirrored-repeat and clamp-to-edge ones)
            elif e['kind'] == 'tex_ubo': e['samp_tex'] = True
            return e
    e.update(kind='?'); return e

# Binary reflection (dm/android/gfx_vk.h dmsv_refl / dmsv_bind): header {u32 nbind, u32 c1_len, u32 local[3]}, nbind × 20-byte bindings, then c1.
# binding: u8 kind, u8 desc (descriptor type), u8 dim (SPIR-V Dim, 0xff none), u8 flags (1 arrayed, 2 multisampled, 4 written, 8 fetch1d, 16 read by record), u16 binding, u16 count,
#          i16 reg, u8 samp (sampler source), u8 fmt (SPIR-V image format), i32 off, i32 samp_arg
KIND = {'support': 0, 'cbuf': 1, 'c1': 2, 'drvcb': 3, 'sbuf': 4, 'ubo_ptr': 5, 'sbuf_ubo': 6, 'tex': 7, 'tbuf': 8, 'img': 9, 'img_tbuf': 10, 'tex_c2a': 11,
        'tex_ubo': 12, 'tbuf_ubo': 13, 'img_ubo': 14, 'texd': 15, 'sampd': 16, 'gmem_map': 17, 'gmem_log': 18,
        'mesh_ctl': 19, 'mesh_taskout': 20, 'mesh_launch': 21, 'mesh_vtx': 22, 'mesh_idx': 23, 'texp': 24, 'sampp': 25, '?': 255}   # in step with gfx_vk.h RK_*
DESC = {'ubo': 0, 'ssbo': 1, 'sampled': 2, 'storage': 3, 'tbuf': 4, 'storage_tbuf': 5, 'image': 6, 'sampler': 7, '?': 255}
SAMP_NONE, SAMP_TEX, SAMP_SLOT, SAMP_ID, SAMP_UBO = 0, 1, 2, 3, 4
kinds_all = collections.Counter()
# A pixel shader's output map (SPH word 18, as dmsh_build.py ps_omap for the Mac chain, upstream 51ecd693b): 4 bits per colour output, R G B A from the low bit. The GPU writes only
# those components of a bound target and leaves the others; the translator stores only them, and Vulkan writes the whole attachment under its colorWriteMask, the others undefined
# (Lichii traced a NaN band above Ocarina of Time's horizon to this: its agl_common depth pass maps output 0 RGBA and output 2 R only). It travels in the pixel shader's header words,
# whose output-location masks use the low 8 bits: word 2 bit 31 = known, the map's low half in word 3 bits 16-31, its high half in word 4 bits 16-31 (gfx_vk_shader.c vk_shader).
# Bundles made before carry no flag: the backend then masks nothing, as before
def ps_omap(code):
    return struct.unpack_from('<I', code, 18 * 4)[0] if code is not None and len(code) >= 0x50 else None
def ps_omap_words(hdr, code_path):
    try: om = ps_omap(open(code_path, 'rb').read()) if code_path else None
    except OSError: om = None
    if om is None: return hdr
    h = list(hdr) + [0] * (3 - len(hdr))
    return [h[0] & 0xffff | 1 << 31, h[1] & 0xffff | (om & 0xffff) << 16, h[2] & 0xffff | (om >> 16) << 16]

def refl_bin(binds, c1, local):
    out = [struct.pack('<5I', len(binds), len(c1), *(list(local) + [1, 1, 1])[:3])]
    for e in binds:
        kind = KIND.get(e['kind'], 255)
        reg = e.get('reg'); reg = -1 if reg is None else reg
        if e['kind'] == 'drvcb': reg = e.get('bank', 0)
        off = e.get('off') if e.get('off') is not None else -1
        samp, sarg = SAMP_NONE, 0
        if e.get('samp_tex'): samp = SAMP_TEX
        elif e.get('samp') is not None: samp, sarg = SAMP_SLOT, e['samp']
        elif e.get('samp_id') is not None: samp, sarg = SAMP_ID, e['samp_id']
        elif e.get('samp_ubo'): samp, sarg = SAMP_UBO, e['samp_ubo'][0] | e['samp_ubo'][1] << 8
        flags = (1 if e.get('arrayed') else 0) | (2 if e.get('ms') else 0) | (4 if e.get('rw') else 0) | (8 if e.get('fetch1d') else 0) | (16 if e.get('rec') else 0)
        if e.get('rec'): sarg = e['rec']   # flag 16, a tex_ubo array read by record: samp_arg = the record shift | the handles of a record's window << 16 (gfx_vk.h DMSV_REC)
        out.append(struct.pack('<BBBBHHhBBii', kind, DESC.get(e['type'], 255), 0xff if e.get('dim') is None else e['dim'], flags, e['binding'], e['count'],
                               reg, samp, e.get('fmt') or 0, off, sarg))
    return b''.join(out) + bytes(c1)

def remap_handles(spv, source, target, expected):
    """Remap a packed handle at stores feeding both texture and sampler array indices."""
    words = list(struct.unpack(f'<{len(spv) // 4}I', spv))
    constants, loads, uses, types = {}, {}, collections.defaultdict(set), {}
    bool_type = None
    instructions = []
    i = 5
    while i < len(words):
        count, op = words[i] >> 16, words[i] & 0xffff
        if not count or i + count > len(words):
            raise ValueError('invalid SPIR-V instruction')
        ins = words[i:i + count]
        instructions.append((op, ins))
        if op == 20:  # OpTypeBool
            bool_type = ins[1]
        elif op == 21 and ins[2] == 32:  # OpTypeInt
            types[ins[1]] = ins[3]
        elif op == 43 and count == 4:  # OpConstant
            constants[ins[2]] = ins[3]
        elif op == 61:  # OpLoad
            loads[ins[2]] = (ins[3], ins[1])
        elif op in (194, 199) and ins[3] in loads:  # ShiftRightLogical / BitwiseAnd
            uses[loads[ins[3]]].add((op, constants.get(ins[4])))
        i += count

    handles = {ptr: typ for (ptr, typ), ops in uses.items()
               if typ in types and {(194, 20), (199, 0xfffff)} <= ops}
    if not bool_type or not expected or len(handles) != expected or len(set(handles.values())) != 1:
        raise ValueError('packed handle shader interface changed')
    typ = next(iter(handles.values()))
    raw, slot = words[3], words[3] + 1
    out = words[:5]
    out[3] += 2
    inserted = False
    stores = []
    for op, ins in instructions:
        if op == 54 and not inserted:  # constants must precede OpFunction
            out.extend([4 << 16 | 43, typ, raw, source, 4 << 16 | 43, typ, slot, target])
            inserted = True
        if op == 62 and ins[1] in handles:  # OpStore
            stores.append(ins[1])
            cond, value = out[3], out[3] + 1
            out[3] += 2
            out.extend([5 << 16 | 170, bool_type, cond, ins[2], raw])  # OpIEqual
            out.extend([6 << 16 | 169, typ, value, cond, slot, ins[2]])  # OpSelect
            ins[2] = value
        out.extend(ins)
    if sorted(stores) != sorted(handles):
        raise ValueError('expected one assignment per packed handle')
    return struct.pack(f'<{len(out)}I', *out)

def int_inputs(spv):
    """A vertex shader's inputs that it uses only as integers → {location: 'sint' / 'uint'} (dmsh_build.py int_inputs, the Mac chain's, from SPIR-V instead of MSL): every load of the input
    (whole, or one component through an access chain) is used only by OpBitcast. Maxwell does no type conversion reading vertex attribute registers: an integer format's bit pattern
    reaches the register and the shader bit-casts it. The answer table has no attribute types, so the translator declared every input float, the pipeline fed the integer format
    into a float input (undefined in Vulkan) before the bit casts: Dark Souls Remastered's scene vertex shaders read their RGBA16I attribute (loc 5) only through bit casts.
    Declared an integer (signed when a cast is to a signed type), the pipeline takes the integer format of the same layout (gfx_vk_exec.c vertex_format)"""
    w = struct.unpack(f'<{len(spv) // 4}I', spv); i = 5; loc, inputs, chain, loads, uses, other = {}, set(), {}, {}, collections.defaultdict(int), set()
    ins, body, signed, sint, locals_ = [], [], {}, set(), set()
    in_function = False
    while i < len(w):
        n = w[i] >> 16; op = w[i] & 0xffff
        if n == 0: break
        inst = (op, w[i + 1:i + n]); ins.append(inst); i += n
        if op == 54: in_function = True    # OpFunction
        if in_function: body.append(inst)
        if op == 56: in_function = False   # OpFunctionEnd
    for op, a in ins:
        if op == OP_DECORATE and len(a) > 2 and a[1] == 30: loc[a[0]] = a[2]   # Location
        elif op == OP_VARIABLE and a[2] == 1: inputs.add(a[1])                 # Input storage class
        elif op == OP_VARIABLE and len(a) == 3 and a[2] == 7: locals_.add(a[1])  # Function, without an initializer
        elif op == 21: signed[a[0]] = bool(a[2])                               # OpTypeInt width signedness
        elif op == 23 and a[1] in signed: signed[a[0]] = signed[a[1]]          # OpTypeVector of an int
    for op, a in body:
        if op == 65 and a[2] in inputs: chain[a[1]] = a[2]                     # OpAccessChain into an input
    for op, a in body:
        if op == 61 and (a[2] in inputs or a[2] in chain): loads[a[1]] = a[2] if a[2] in inputs else chain[a[2]]   # OpLoad

    # The translator can spill an input component into a uniquely assigned function local before using it as an index.
    # Follow that copy only when the pointer never escapes and no other store can change the value.
    def operands(op, a):
        # OpExtInst's instruction number is a literal, e.g. GLSL.std.450 Fma is 50.
        return a[:3] + a[4:] if op == 12 else a

    stores, local_reads, unsafe = {}, collections.defaultdict(list), set()
    for op, a in body:
        if op == 61:   # OpLoad
            if a[2] in locals_: local_reads[a[2]].append(a[1])
        elif op == 62:   # OpStore
            if a[0] in stores or a[1] in locals_: unsafe.update(x for x in a[:2] if x in locals_)
            if a[0] in locals_: stores[a[0]] = a[1]
        elif op == OP_VARIABLE:
            unsafe.update(locals_.intersection(a[3:]))   # a local used as another variable's initializer
        elif op not in (5, 6, 71, 72):
            unsafe.update(locals_.intersection(operands(op, a)))
    copies = collections.defaultdict(list)
    for dest, value in stores.items():
        if dest not in unsafe: copies[value].extend(local_reads[dest])
    for op, a in body:
        if op == 83: copies[a[2]].append(a[1])   # OpCopyObject traverses SSA copies of the value
    pending = list(loads)
    for value in pending:
        for copied in copies.get(value, ()):
            if copied not in loads:
                loads[copied] = loads[value]
                pending.append(copied)
    for op, a in body:
        if op in (61, 65, 83): continue   # loads, access chains and SSA copies
        if op == 62 and a[0] in stores and a[0] not in unsafe: continue   # uses were followed through the local
        ops = a[2:] if op == 124 else operands(op, a)   # OpBitcast: result type, result, operand
        for x in ops:
            if x not in loads: continue
            if op == 124 and a[0] in signed:
                uses[loads[x]] += 1
                if signed.get(a[0]): sint.add(loads[x])   # cast to a signed type: declared int, so a SINT format's fetch matches the input's numeric type
            else: other.add(loads[x])
    return {str(loc[v]): 'sint' if v in sint else 'uint' for v in uses if v not in other and v in loc}

def main():
    handle_remaps = {}
    table = GAME.table('android_shader_handles.tsv')
    if table.exists():
        for line in table.read_text().splitlines():
            if line and not line.startswith('#'):
                key, source, target, sites = line.split()
                handle_remaps[key] = int(source, 0), int(target, 0), int(sites)
    pc, loc = {}, {}
    for ln in Path(MAP).read_text(encoding='utf-8').splitlines():
        c = ln.rstrip('\n').split('\t')
        if len(c) > 4 and c[0].endswith('.bin'): loc.setdefault(c[3], (c[0], int(c[1])))
    cap = {k: v for k, v in captured(a.capture).items() if k not in loc}
    if cap: print(f'{len(cap)} shaders captured at run time: {" ".join(f"{k} ({st})" for k, (st, _) in sorted(cap.items()))}', flush=True)
    keys = sorted(k for k in (a.keys.split(',') if a.keys else [*loc, *cap]) if k in loc or k in cap)
    packs = {}
    w = tempfile.mkdtemp(prefix='shvk_', dir=os.environ.get('WORK'))
    jobs, c1s, stages = {}, {}, {}
    for k in keys:
        if k in cap: stages[k], rec = cap[k]
        else:
            name, idx = loc[k]
            if name not in packs: packs[name] = records((Path(a.pkg) / name).read_bytes())
            stages[k], rec = name[:2], packs[name][idx]
        jobs[k], c1s[k] = job_for(k, stages[k], rec, w)
        if a.depth_remap: jobs[k]['depth_remap'] = True
    # A geometry shader's input primitive is the draw's (Maxwell's shader header doesn't say it; Ryujinx asks the GPU state): one translation for each kind, as the Mac
    # chain's _g0.._g4 (dmsh_build.py), triangles under the shader's own key and the others under gs_variant_key, chosen by the pipeline's topology (gfx_vk_shader.c
    # vk_shader_gs_topo). Xenoblade Chronicles 3's particle updates draw points into theirs: read as triangles, each took three particles as one and their records came out wrong
    gs_var = {}
    for k in [k for k in keys if stages[k] == 'gs']:
        for t in (0, 1, 2, 4):
            vk_ = f'{k}_t{t}'; jobs[vk_] = {**jobs[k], 'key': vk_, 'gs_input': t}; c1s[vk_] = c1s[k]; stages[vk_] = 'gs'; gs_var[vk_] = gs_variant_key(int(k, 16), t)
    keys = keys + sorted(gs_var)
    if not keys: raise ValueError('no shaders selected for export')
    if a.report and os.path.abspath(a.report) == os.path.abspath(a.out): raise ValueError('shader report must not overwrite the bundle')
    batch_errors, failures, rs = {}, {}, []
    def xl(ch):
        result = None
        try:
            jp = os.path.join(w, f'job_{abs(hash(ch[0]))}.json'); Path(jp).write_text(json.dumps([jobs[k] for k in ch]), encoding='utf-8')
            result = subprocess.run([a.dotnet, XLATE_DLL, jp, w], capture_output=True, text=True, errors='replace')
            shader_products.check_batch(result, len(ch))
            return result, None
        except Exception as e:
            return result, str(e)
    def translate(selected):
        chunks = [selected[i::a.jobs] for i in range(a.jobs) if selected[i::a.jobs]]
        with cf.ThreadPoolExecutor(len(chunks)) as ex:
            for ch, (result, error) in zip(chunks, ex.map(xl, chunks)):
                if result is not None: rs.append(result)
                # A failed process may have written valid products before it stopped.
                # Keep its diagnostic for keys with no output, and validate each product.
                batch_errors.update(dict.fromkeys(ch, error))
    print(f'translating {len(keys)} shaders in {min(a.jobs, len(keys))} batches ...', flush=True)
    translate(keys)
    # second pass (as the Mac chain's dmsh_build.py finish): vertex shaders with inputs used only as integers, translated again with those inputs reported as integers (int_inputs)
    again = []
    for k in keys:
        if stages[k] != 'vs' or k in failures: continue
        try:
            product = shader_products.output(w, k, STAGES[stages[k]])
            if product is None: continue
            extra = {l: t for l, t in int_inputs(product[0]).items() if l not in jobs[k]['attr']}
            if extra:
                jobs[k]['attr'].update(extra)
                # A failed retry must not retain the first pass's incompatible input interface.
                for suffix in ('.spv', '.res.json'): os.unlink(os.path.join(w, k + suffix))
                again.append(k)
        except Exception as e: failures[k] = str(e)
    if again:
        print(f'translating {len(again)} vertex shaders again with their integer inputs ...', flush=True)
        translate(again)
    errs = collections.Counter()
    for r in rs:
        for ln in r.stderr.splitlines():
            if ln.strip(): errs[ln.strip()[:120]] += 1
    entries, fails, failed, pooled = [], collections.Counter(), [], collections.Counter()   # pooled: shaders per stage whose texture and sampler pool arrays go to the backend's pool tables
    padded = {}   # key → shader_padwave.pad's account of a compute kernel padded from PAD_WAVE to 2 * PAD_WAVE lanes
    pv_fs = {}   # fragment shaders whose per-vertex reads became flat inputs (per_vertex = gs): their SPIR-V and the flat locations, for the geometry shaders below
    # the report's inventory (shader_products.check_bundle): every key asked for, then the shaders generated beside them as they are made (a mesh shader's
    # pass-through vertex shader, the geometry shaders of fragment shaders with per-vertex inputs)
    expected = [[f'{gs_var[k] if k in gs_var else int(k, 16):016x}', STAGES[stages[k]]] for k in keys]
    if len({k for k, _ in expected}) != len(expected): raise ValueError('shader keys collide with geometry variants')
    for k in keys:
        try:
            if k in failures: raise ValueError(failures[k])
            if k in mesh_jobs:   # a task or mesh kernel: no ordinary stage's product (shader_products.output); its wrap below checks it
                spv_p, res_p = os.path.join(w, k + '.spv'), os.path.join(w, k + '.res.json')
                if not os.path.exists(spv_p): raise ValueError(batch_errors.get(k) or 'no output')
                spv = open(spv_p, 'rb').read(); res = json.load(open(res_p)) if os.path.exists(res_p) else {}
            else:
                product = shader_products.output(w, k, STAGES[stages[k]])
                if product is None: raise ValueError(batch_errors.get(k) or 'no output')
                spv, res = product
            mesh_vs = None; fw_form = None
            if k in mesh_jobs:   # a task or mesh kernel: wrapped for the compute emulation, and a mesh shader's pass-through vertex shader beside it (shader_meshwrap.py)
                mi, mlay, msize = mesh_jobs[k]
                if MESH_FW and mi['kind'] == 'ms':   # the firmware form too (nx2android's Turnip, the Adreno 830's firmware mesh path), under shader_meshwrap.fw_key
                    try: fmi = dict(mi); fw_form = (shader_meshwrap.wrap(spv, fmi, mlay, msize, fw=True), shader_meshwrap.vertex_shader_fw(fmi), fmi)
                    except ValueError as e: nvn2_notes[f'mesh kernels without the firmware form: {e}'] += 1
                try: mst = {}; spv = shader_meshwrap.wrap(spv, mi, mlay, msize, stats=mst); mesh_vs = shader_meshwrap.vertex_shader(mi) if mi['kind'] == 'ms' else None
                except ValueError as e: raise ValueError(f'{stages[k]} kernel not drawn: mesh: {e}') from e
                nvn2_notes['task / mesh kernels storing their outputs in place' if mst.get('direct') else 'task / mesh kernels with the stage memory whole in shared memory'] += 1
            if CS_PACK and stages[k] == 'cs' and k not in mesh_jobs and shader_cspack.wants(spv):   # (before the reflection: the header carries the 64-lane local size)
                try: spv, _ = shader_cspack.pack(spv); nvn2_notes['compute kernels of 32 lanes packed two workgroups a 64-lane workgroup (android_cs_pack)'] += 1
                except ValueError as e: nvn2_notes[f'compute kernels of 32 lanes not packed: {e}'] += 1
            if PAD_WAVE and stages[k] == 'cs' and k not in mesh_jobs and shader_padwave.wants_pad(spv, PAD_WAVE):   # (before the reflection: the bundle header carries the padded local size)
                try: spv, pst = shader_padwave.pad(spv, 2 * PAD_WAVE); padded[k] = pst
                except ValueError as e: fails['pad_wave: ' + str(e)] += 1; print(f'[RED] {k} (cs): not padded to {2 * PAD_WAVE} lanes, left at {PAD_WAVE}: {e}', flush=True)
            binds, local, io = spirv_bindings(spv)
            if k not in mesh_jobs: shader_products.validate_bindings(binds, res)
            if k in handle_remaps:
                spv = remap_handles(spv, *handle_remaps[k])
            st = stages[k]
            if any(b['binding'] > 0xffff or b['count'] > 0xffff for b in binds):
                # The translator could not trace a handle to a constant-buffer word and indexed the texture and sampler pools (classify's pools: 2^20 textures, 4096 samplers): the arrays
                # and the bindings past them do not fit refl_bin's 16-bit fields. In a graphics stage the bindings are renumbered densely (compact_bindings) and the pool arrays' counts
                # saturate (the backend reads their lengths from the SPIR-V and cuts them to its tables', gfx_vk_shader.c); the pools are bound from set 0, the texture table set. A compute,
                # task or mesh kernel's set 0 is its own (gfx_vk_shader.c set_of; Welcome Tour's two Ampere compute shaders that index their textures at run time): left out, counted apart
                why = None
                if st not in ('vs', 'ps', 'gs', 'hs', 'ds'): why = 'bindless arrays (a compute, task or mesh kernel: no pool table set for compute)'
                elif not any(pool_array(b) for b in binds) or any(b['count'] > 0xffff and not pool_array(b) for b in binds): why = 'bindless arrays (reflection past 16 bits)'
                if why: raise ValueError(f'{st}: bindless texture arrays, left out of the bundle ({why})')
                spv = compact_bindings(spv, binds)
                for b in binds:
                    if pool_array(b): b['count'] = min(b['count'], 0xffff)
                pooled[st] += 1
            cl = [classify(st, b, res) for b in binds]
            for e in cl: kinds_all[e['kind']] += 1
            # header words 2-4: a compute shader's local size; a vertex shader's input locations (all, signed int, unsigned int); a pixel shader's output locations
            hdr3 = shader_meshwrap.facts(mesh_jobs[k][0]) if k in mesh_jobs else (local or jobs[k].get('local') or [1, 1, 1]) if st == 'cs' else io[1] if st == 'vs' else io[3] if st == 'ps' else [0, 0, 0]
            if st == 'ps' and k not in mesh_jobs: hdr3 = ps_omap_words(hdr3, jobs[k].get('code'))
            entries.append((gs_var[k] if k in gs_var else int(k, 16), STAGES.get(st, 0), spv, refl_bin(cl, c1s[k], hdr3)))
            if fw_form:   # the firmware form: its kernel (the same bindings and handles as the emulation's) and its pass-through vertex stage
                fspv, fvs, fmi = fw_form; fk = shader_meshwrap.fw_key(int(k, 16))
                if k in handle_remaps: fspv = remap_handles(fspv, *handle_remaps[k])
                fb, _, _ = spirv_bindings(fspv)
                entries.append((fk, STAGES[st], fspv, refl_bin([classify(st, b, res) for b in fb], c1s[k], shader_meshwrap.facts(fmi))))
                expected.append([f'{fk:016x}', STAGES[st]])
                vb, _, vio = spirv_bindings(fvs); entries.append((shader_meshwrap.mesh_vs_key(fk), STAGES['vs'], fvs, refl_bin([classify('vs', b, {}) for b in vb], b'', vio[1])))
                expected.append([f'{shader_meshwrap.mesh_vs_key(fk):016x}', STAGES['vs']])
                nvn2_notes['mesh kernels with the firmware form'] += 1
            if mesh_vs:
                vb, _, vio = spirv_bindings(mesh_vs); entries.append((shader_meshwrap.mesh_vs_key(int(k, 16)), STAGES['vs'], mesh_vs, refl_bin([classify('vs', b, {}) for b in vb], b'', vio[1])))
                expected.append([f'{shader_meshwrap.mesh_vs_key(int(k, 16)):016x}', STAGES['vs']])
                nvn2_notes['mesh shaders with a pass-through vertex shader'] += 1
            if st == 'ps' and res.get('per_vertex_gs'): pv_fs[k] = (spv, res['per_vertex_gs'])
        except Exception as e:
            reason = str(e)
            failed.append([f'{gs_var[k] if k in gs_var else int(k, 16):016x}', reason])
            fails[reason] += 1
            print(f'[RED] {failed[-1][0]}: {reason}', flush=True)
    # the pass-through geometry shaders of the fragment shaders with per-vertex inputs (see the header): triangles under pv_gs_key, the other input primitives under
    # gs_variant_key of it, chosen by the draw's topology as a game's own (gfx_vk_shader.c vk_shader_gs_topo). No bindings, no c1: the reflection is empty
    pv_gs, pv_bad = 0, 0
    for k, (spv, pvmap) in sorted(pv_fs.items()):
        gk = shader_pvgs.pv_gs_key(int(k, 16))
        try: made = {t: shader_pvgs.pv_geometry(spv, pvmap, t) for t in (0, 1, 2, 3, 4)}
        except ValueError as e: pv_bad += 1; print(f'[RED] {k} (ps): reads inputs per vertex, but no pass-through geometry shader could be made: {e}; its per-vertex inputs go unwritten', flush=True); continue
        for t, g in made.items():
            entries.append((gk if t == 3 else gs_variant_key(gk, t), STAGES['gs'], g, refl_bin([], b'', [0, 0, 0])))
            expected.append([f'{gk if t == 3 else gs_variant_key(gk, t):016x}', STAGES['gs']])
        pv_gs += 1
    if pv_fs: print(f'{len(pv_fs)} fragment shaders read inputs per vertex (per_vertex gs): pass-through geometry shaders generated for {pv_gs}, {pv_bad} failed '
                    f'(flat locations {sorted({t for _, m in pv_fs.values() for v in m.values() for t in v})})', flush=True)
    if a.zstd: print(f'compressing {len(entries)} shaders (zstd level {a.zstd}, {a.jobs} threads) ...', flush=True)
    ver, raw, stored = dmsv.write(a.out, entries, level=a.zstd, jobs=a.jobs)
    if a.report:
        with open(a.report, 'w', encoding='utf-8') as f: json.dump(dict(schema=1, expected=expected, failed=failed), f)
    print(f'{len(entries)} of {len(keys) + 5 * pv_gs + nvn2_notes["mesh shaders with a pass-through vertex shader"]} shaders → {a.out} ({os.path.getsize(a.out) / 2**20:.1f} MB, version {ver}: SPIR-V {raw / 2**20:.1f} MB'
          f'{f", {stored / 2**20:.1f} MB compressed" if ver > 1 else ""}); failed: {dict(fails)}; binding kinds: {dict(kinds_all)}')
    for e, n in errs.most_common(8): print(f'  translator: {n:5d}  {e}')
    if padded:
        se = collections.Counter()
        for st_ in padded.values(): se.update(st_['stores']); se['atomics'] += st_['atomics']; se['image_writes'] += st_['image_writes']
        print(f'{len(padded)} compute kernels of {PAD_WAVE}xNx1 lanes with subgroup operations padded to {2 * PAD_WAVE}xNx1 (android_pad_wave; shader_padwave.py), side effects predicated: {dict(se)}: '
              f'{" ".join(f"{k} ({"x".join(map(str, v["local"]))})" for k, v in sorted(padded.items()))}', flush=True)
    if pooled: print(f'{sum(pooled.values())} shaders index the texture and sampler pools by handle ID (bound from the pool tables, gfx_vk_exec.c tbl_set; DM_VK_POOL_N): {dict(pooled)}', flush=True)
    arch = collections.Counter('sm86' if jobs[k].get('arch') == 'sm86' else 'maxwell' for k in keys)
    if arch['sm86']: print(f'NVN2 (Switch 2) shaders: {arch["sm86"]} of {len(keys)} translated as Ampere' + ''.join(f'; {n} {e}' for e, n in nvn2_notes.most_common()), flush=True)

main()
