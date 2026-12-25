#!/usr/bin/env python3
"""Compare real fast-storage planning with fresh canonical stage_set collection."""
from pathlib import Path
import argparse
import subprocess
import struct

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("--vulkan-include",type=Path,required=True)
ap.add_argument("--benchmark",action="store_true")
ap.add_argument("--bundle",type=Path,help="Optional local DMSV bundle; only selected reflection enters generated dist fixture")
a=ap.parse_args()
repo=Path(__file__).resolve().parents[5];source=repo/"nxnative/dm/android"
out=repo/"dist/native-host-test";out.mkdir(parents=True,exist_ok=True)
exe=(source/"gfx_vk_exec.c").read_text();header=(source/"gfx_vk.h").read_text()
def function(name):
 import re
 # Locate a definition (not a forward declaration), then balance C braces.
 m=re.search(r"(?:^|\n)(?:static\s+)?(?:inline\s+)?[A-Za-z_][\w\s*]*\b"+name+r"\s*\([^;{}]*\)\s*\{",exe)
 if not m:raise ValueError("missing source function "+name)
 start=m.start();i=m.end();depth=1;state="code"
 while depth:
  c=exe[i];n=exe[i+1:i+2]
  if state=="code":
   if c=="/" and n=="*":state="comment";i+=1
   elif c=="/" and n=="/":state="line";i+=1
   elif c in "\"'":state=c
   elif c=="{":depth+=1
   elif c=="}":depth-=1
  elif state=="comment":
   if c=="*" and n=="/":state="code";i+=1
  elif state=="line":
   if c=="\n":state="code"
  elif c=="\\":i+=1
  elif c==state:state="code"
  i+=1
 result=exe[start:i]+"\n"
 if name in ("stage_set","set_memo_get"):
  pos=result.index("{")+1;result=result[:pos]+"test_"+name+"_calls++;"+result[pos:]
 return result
types=header[header.index("enum { RK_SUPPORT"):header.index("} vkshader_t;")+len("} vkshader_t;")]
state=exe[exe.index("static struct {\n    const prog_t *prog"):exe.index("static p_tf_bind")]
pkend=exe.index("} pkey;")+len("} pkey;");pkstart=exe.rfind("typedef struct {",0,pkend)
pkey=exe[pkstart:pkend]
memo=exe[exe.index("enum { MEMO_CB ="):exe.index("// A cached shader may be rebound")]
fdstart=exe.index("static struct { int ok, prim, indexed")
fdend=exe.index("static int g_fd_mode",fdstart)
fd=exe[fdstart:fdend]
game="static const int have_game=0;\nstatic const uint64_t game_keys[3]={0};\nstatic const unsigned game_nbind[3]={0};\nstatic const dmsv_bind game_bindings[3][96]={0};\n"
if a.bundle:
 keys=[0x02cf8a8ca2e6bbd4,0x0021380e1ec1bb49,0x10e32316b34bc8ff]
 bindings={}
 with a.bundle.open("rb") as f:
  h=f.read(12)
  if h[:4]!=b"DMSV" or struct.unpack_from("<I",h,4)[0] not in (1,2):raise ValueError("bad DMSV header")
  count=struct.unpack_from("<I",h,8)[0];index=f.read(count*32)
  for i in range(count):
   key,stage,_,_,roff,rlen,_=struct.unpack_from("<Q6I",index,32*i)
   if key not in keys:continue
   assert stage==keys.index(key)
   f.seek(roff);refl=f.read(rlen);nb=struct.unpack_from("<I",refl)[0]
   assert nb<=96 and 20+20*nb<=rlen
   bindings[key]=[struct.unpack_from("<4B2Hh2B2i",refl,20+20*j) for j in range(nb)]
 if set(bindings)!=set(keys):raise ValueError("selected representative shader missing")
 game="static const int have_game=1;\nstatic const uint64_t game_keys[3]={"+",".join(hex(k)+"ull" for k in keys)+"};\n"
 game+="static const unsigned game_nbind[3]={"+",".join(str(len(bindings[k])) for k in keys)+"};\n"
 game+="static const dmsv_bind game_bindings[3][96]={"+",".join("{"+",".join("{"+",".join(map(str,b))+"}" for b in bindings[k])+"}" for k in keys)+"};\n"
# Actual table validator is retained. This fixture is deliberately non-table;
# a ring requirement must refuse, never pass through a synthetic successful ring.
start=exe.index("enum table_reuse_reason {");end=exe.index("};",start)+2
table_guard=exe[start:end]+"\n"
def source_typedef(name):
 end=exe.index("} "+name+";")+len("} "+name+";");start=exe.rfind("typedef struct {",0,end)
 return exe[start:end]+"\n"
table_guard+=source_typedef("ring_slot")+source_typedef("tbl_ring_identity")+source_typedef("tbl_overflow_identity")
table_guard+=next(x for x in exe.splitlines() if x.startswith("static struct { ring_slot slot; tbl_overflow_identity id;"))+"\n"
table_guard+=r"""
static int g_table_fast_draw=1,g_ring_on,g_ring_one,g_ring_cur=-1,g_ring_cold;
static uint64_t g_table_attempts,g_table_admitted,g_table_refused[TFR_COUNT];
static uint64_t g_tbl_overflow_saved,g_tbl_overflow_hits,g_tbl_overflow_changed;
enum {RING_N=6};static int g_ring_n=RING_N;static ring_slot g_ring[RING_N];
static uint64_t g_tex_gen_why[4];static int g_pool_tex_base,g_pool_samp_base;
static int vk_ubd_pending(void){return 0;} /* this fixture has no deferred writes */
static uint64_t nvn_replaying_job(void){return 0;}
static uint64_t mtl_last_fence(void){return 0;}
static uint64_t vk_droplog_seq(void){return 0;}
static uint64_t pool_mark_gen(void){return 0;}
/* This fixture has no registry job lease: table admission must fail closed.
   The table fixture exercises these exact helpers against available leases. */
static int vk_registry_snapshot(uint64_t *t,uint64_t *s){(void)t;(void)s;return 0;}
static int vk_reglog_pending(uint64_t p,uint64_t job){(void)p;(void)job;return 1;}
"""
for n in ("ring_fullgen","tbl_ring_identity_fill","tbl_ring_reuse_reason","tbl_overflow_identity_get",
          "tbl_overflow_identity_equal","tbl_overflow_reuse_reason","tbl_overflow_save"):
 table_guard+=function(n)
table_guard+=function("fd_table_reuse_reason")
parts=[
 (Path(__file__).with_name("fast_storage_fixture.c")).read_text().split("/* PRODUCTION INSERT */")[0],
 types,"\n",state,pkey,"\n",
 "\n".join(line for line in exe.splitlines() if line.startswith("static int g_fast_storage,") or line.startswith("static uint64_t g_fstorage_verify_hash["))+"\n",
 (Path(__file__).with_name("fast_storage_fixture.c")).read_text().split("/* PRODUCTION INSERT */")[1].split("/* MEMO INSERT */")[0],
 memo,function("ro_ubo_clamp_range"),function("storage_dynamic_offset"),function("fnv"),function("memo_buffer"),function("set_memo_ok"),
 function("xubo_dyn"),function("set_memo_get"),function("stage_set"),fd,function("fd_shader"),function("fd_reads_ssbo"),table_guard,function("fd_same"),
 (source/"gfx_vk_fast_storage.inc").read_text(),game,
 (Path(__file__).with_name("fast_storage_fixture.c")).read_text().split("/* MEMO INSERT */")[1]
]
translation=out/"fast_storage.c";translation.write_text("".join(parts))
cmd=["cc","-std=gnu11","-g","-O2" if a.benchmark else "-O1","-Wall","-Wextra","-Werror","-Wno-missing-field-initializers","-Wno-unused-variable","-Wno-unused-function","-Wno-misleading-indentation","-Wno-sign-compare"]
if not a.benchmark:cmd+=["-fsanitize=address,undefined","-fno-omit-frame-pointer"]
for inc in [a.vulkan_include,source,repo/"nxnative/dm/gfx/nvn",repo/"nxnative/dm/gfx/nvn/include"]:cmd+=["-I"+str(inc)]
binary=out/("fast_storage_bench" if a.benchmark else "fast_storage")
subprocess.run(cmd+[str(translation),"-o",str(binary)],check=True)
subprocess.run([str(binary)]+(["--benchmark"] if a.benchmark else []),check=True)
