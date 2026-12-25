"""Actual table construction: pool bases, rebased samplers, kinds and immutable sets."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "nxnative/dm/android/gfx_vk_exec.c"


def function(source, name):
    start = source.index(name)
    return source[start:source.index("\n}\n", start) + 3]


def fixture(source):
    header = (ROOT / "nxnative/dm/android/gfx_vk.h").read_text(encoding='utf-8')
    defs = header[header.index("enum { RK_SUPPORT"):header.index("_Static_assert(sizeof(dmsv_bind)")]
    start = source.index("static struct { uint64_t h, epoch, tex, samp;")
    cache = source[start:source.index("// ---------------- the pool tables' ring", start)]
    cache += "\nstatic VkDescriptorSet tbl_ring(int st,unsigned mask){(void)st;(void)mask;if(exhausted)g_ring_none++;return VK_NULL_HANDLE;}\n"
    cache += "static void pool_prefetch(void){}\n"   # (prepare_draw's once-a-present prefetch of pool images: DM_VK_POOL_PREFETCH, off here)
    kinds = function(source, "static unsigned tbl_kinds(") if "static unsigned tbl_kinds(" in source else ""
    draw = function(source, "static int prepare_draw(")
    start = draw.index("    vkshader_t *ts = NULL;")
    # the stage loop and the table set; it ends at the pass-order check that follows them (g_order_check), where there is one
    end = draw.index("    if (g_order_check)", start) if "    if (g_order_check)" in draw else draw.index("    uint64_t tdesc =", start)
    selection = draw[start:end]
    return r"""
#ifdef __clang__
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wunused-but-set-global"
#pragma clang diagnostic ignored "-Wself-assign"
#endif
#include <vulkan/vulkan_core.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include "nvn_hmap.h"
DEFINITIONS
enum { TBL_SLOTS=3, POOL_TEX_SLOTS=4, POOL_B0=3, POOL_SAMP_B=7, SET0_BINDINGS=8 };
#define H(type,n) ((type)(uintptr_t)(n))
#define VKLOG(...) mock_log(__VA_ARGS__)
static unsigned trace_notes;
static void mock_log(const char *format, ...){if(strstr(format,"  table set "))trace_notes++;}
#define VKRED_ONCE(...) ((void)0)
typedef struct { uint64_t addr,size; } p_bind_buf;
typedef struct { uint64_t end; } vkpool_t;
typedef struct { int set_target,target; } view_t;
typedef struct { struct { int target,width,height,depth,format; } d; struct {uint64_t size;} L; } tex_t;
typedef struct {uint64_t last_use;} vkimg_t;
typedef struct {uint64_t key;int ntbl,npool,tbl_reg,tbl_off,tbl_rec,nbind,set;uint8_t tbl[96];const dmsv_bind*b;} vkshader_t;
typedef struct { uint64_t pool; int64_t off, size; } stimg_t;
typedef struct { int nimg; stimg_t img[32]; } set_memo_t;
typedef struct { struct { uint64_t job; } ring; } tbl_overflow_identity;
enum { TFR_OK = 0, TFR_NO = 1 };
static int g_native_compiling, g_ring_on, g_ring_one, g_x_nosetmemo, storage_check, g_fstorage_collecting, g_prof_on;
static VkDescriptorSet g_native_table;
static struct { struct { int valid; VkDescriptorSet set; } slot; } g_tbl_overflow;
static uint64_t g_fstorage_verify_hash[3], g_prof2_ns[16], g_table_canonical;
static set_memo_t *g_smcur[3], *g_smown[3], *g_smsaved[3];
static stimg_t g_stimg[3][32];
static int exhausted, patch_calls, patch_ok;
static int tbl_overflow_identity_get(tbl_overflow_identity *id) { id->ring.job=1; return exhausted; }
static int tbl_patch_fresh(int st, unsigned mask, VkDescriptorSet set, const tbl_overflow_identity *before) {
 assert(exhausted&&st==0&&mask==17&&set&&before->ring.job==1);
 patch_calls++;return patch_ok;
}
static int tbl_overflow_reuse_reason(VkDescriptorSet set, unsigned kinds, const tbl_overflow_identity *now) { (void)set; (void)kinds; (void)now; return TFR_NO; }
static void tbl_overflow_save(VkDescriptorSet set, unsigned kinds, const tbl_overflow_identity *before, uint64_t logpos) { (void)set; (void)kinds; (void)before; (void)logpos; }
static uint64_t vk_reglog_visible_end(uint64_t before) { (void)before; return 0; }
static void vk_tex_pool_read(int read) { (void)read; }
void vk_reg_fast_report(void) {}
static int pool_mark_real(void) { return 0; }
static void idlog_note(int k, int id, int ps, const tex_t *t, const view_t *v, int fits, int ok, int warm, int dummy, const char *where) { (void)k; (void)id; (void)ps; (void)t; (void)v; (void)fits; (void)ok; (void)warm; (void)dummy; (void)where; }
static struct { p_bind_buf ubo[6][16]; vkshader_t *sh[6]; } S;
static struct {VkDevice dev;} V;
static uint64_t g_set_epoch=1,g_tex_gen=1,g_samp_gen=1,clock_,allocs;
static int g_tracing,g_x_nosetc,g_x_nosetc_bits,g_pool_tex_base,g_pool_samp_base,g_var_now,g_fs_buffer_collect;
static uint64_t g_ring_full,g_ring_patch,g_ring_ids,g_ring_hits,g_ring_none,g_ring_ns;
static uint64_t g_ring_why[6],g_ring_full_ns,g_ring_patch_ns,g_ring_chunks,g_ring_chunk_ns;
static int g_ring_chunk=1;
static uint64_t g_tbl_overflow_saved,g_tbl_overflow_hits,g_tbl_overflow_changed;
static int g_pool_strict,g_pdum_lo=-1,g_pdum_hi,g_pdum_nf;
static unsigned g_pdum_kinds,g_pdum_f[16];
uint64_t g_tex_gen_why[4];
static uint64_t g_num_um,g_num_im;
static uint32_t pool_generation=1, writes[256], resolves[4], sampler_resolves;
static VkDescriptorImageInfo captured[256][8][8];
static uint32_t input_words[16]={1,0,2,0};
static tex_t texture={.d={1,16,16,1,122},.L={4}};
static uint64_t current_texture_seq=1,current_sampler_seq=1,refreshes,dirty_uploads;
static int snapshot_valid=1,content_dirty,refresh_change,refresh_fail,pool_ok=2,current_slot;
static uint64_t leases[256],lease_clock;static int owners[256],used[256];
static vkimg_t refreshed;
static int vk_registry_snapshot(uint64_t *t,uint64_t *s){*t=current_texture_seq;*s=current_sampler_seq;return snapshot_valid;}
static uint64_t vk_descriptor_lease(VkDescriptorSet set,int rewrite){
 uintptr_t i=(uintptr_t)set;if(!used[i]||owners[i]!=current_slot)return 0;
 if(rewrite)leases[i]=++lease_clock;
 return leases[i];
}
static int vk_descriptor_claim(VkDescriptorSet set,uint64_t lease){
 uintptr_t i=(uintptr_t)set;
 if(!getenv("DM_VK_DPX_REUSE")||used[i]||owners[i]!=current_slot||leases[i]!=lease)return 0;
 used[i]=1;return 1;
}
static void completed_slot(int slot){current_slot=slot;g_set_epoch++;for(int i=1;i<256;i++)if(owners[i]==slot)used[i]=0;}
static vkimg_t *vk_tex(const tex_t *t){
 (void)t;refreshes++;if(content_dirty){dirty_uploads++;content_dirty=0;}
 if(refresh_change){g_tex_gen++;refresh_change=0;}return refresh_fail?NULL:&refreshed;
}
static uint64_t mtl_last_fence(void){return 90;}
static void vk_texdump_note(vkimg_t *im){assert(im);}
static uint64_t tick(void){return ++clock_;}
static int vk_tbl_n(void){return 2;} static int vk_pool_n(void){return 8;} static int vk_pool_samp_n(void){return 4;}
static uint32_t vk_pool_gen(void){return pool_generation;}
static vkpool_t *vk_pool_peek(uint64_t a,uint64_t n){static vkpool_t p={999999};(void)a;(void)n;return &p;}
static void vk_ubd_read(uint64_t a,uint64_t n,uint8_t *d){(void)a;memcpy(d,input_words,n);}
static VkDescriptorSetLayout vk_tbl_dsl(void){return H(VkDescriptorSetLayout,1);}
static VkDescriptorSet vk_alloc_set(VkDescriptorSetLayout l){(void)l;assert(allocs<255);++allocs;leases[allocs]=++lease_clock;owners[allocs]=current_slot;used[allocs]=1;return H(VkDescriptorSet,allocs);}
static VkImageView vk_dummy_view(int a,int b,int c,int d,int e){(void)a;(void)b;(void)c;(void)d;(void)e;return H(VkImageView,999);}
static VkSampler vk_dummy_sampler(void){return H(VkSampler,999);}
static void vk_tex_pool_fill(int on){(void)on;}
static int vk_tex_id_max(void){return g_pool_tex_base+3;}
static int vk_samp_id_max(void){return g_pool_samp_base+3;}
static int vk_tex_by_id(int id,const view_t **v,const tex_t **t){(void)id;*v=NULL;*t=&texture;return 1;}
static int view_num(const tex_t *t,const view_t *v){(void)t;(void)v;return 0;}
static int vk_tex_pool_ok(const tex_t *t){(void)t;return pool_ok;}
// the pool read marks (DM_VK_POOL_MARK): unread pool indices (mark_cold bits), IDs that began to be read so far (mark_seq); off unless a mode sets them
static unsigned mark_cold,cold_lookups;static uint64_t mark_seq;
static uint64_t pool_mark_gen(void){return mark_seq;}
static int pool_mark_warm(int k){return !(mark_cold>>k&1);}
static void vk_tex_pool_cold(int on){cold_lookups+=(unsigned)on;}
static int pool_mark_write(VkDescriptorSet s,VkWriteDescriptorSet *w){(void)s;(void)w;return 0;}
static VkSampler vk_samp_by_id(int id){sampler_resolves++;return H(VkSampler,id+1000);}
static void tex_desc_for(int st,const dmsv_bind*b,uint64_t h,VkDescriptorImageInfo*d,int x){
 (void)st;(void)x;unsigned kind=b->dim==3?2:b->dim==2?3:b->flags&1?1:0;resolves[kind]++;
 *d=(VkDescriptorImageInfo){H(VkSampler,h>>20),H(VkImageView,(h&0xfffff)+10000+100000*(b->flags&1)),VK_IMAGE_LAYOUT_GENERAL};
}
static void mock_update(VkDevice dev,uint32_t n,const VkWriteDescriptorSet *w,uint32_t nc,const VkCopyDescriptorSet *copy){
 (void)dev;(void)nc;(void)copy;
 for(unsigned j=0;j<n;j++){uintptr_t set=(uintptr_t)w[j].dstSet;assert(w[j].descriptorCount<=8&&set<256);
  assert(!(writes[set]&(1u<<w[j].dstBinding))); // Sets are written once, never changed after use.
  writes[set]|=1u<<w[j].dstBinding;
  memcpy(captured[set][w[j].dstBinding],w[j].pImageInfo,w[j].descriptorCount*sizeof(VkDescriptorImageInfo));
 }
}
#define vkUpdateDescriptorSets mock_update
HELPERS
static uint64_t g_set_memo;static int g_stn[3],g_coll_st=-1; // the stage loop's image collection (vk_watch), idle here
static VkDescriptorSet stage_set(int st,vkshader_t *shader,uint32_t *offsets,VkDescriptorBufferInfo *indirect){(void)st;(void)shader;(void)offsets;(void)indirect;return VK_NULL_HANDLE;}
static __attribute__((unused)) VkDescriptorSet draw_tables(int discard) {
    struct {int raster_discard;uint64_t um[3],im[3];} k={.raster_discard=discard};
    VkDescriptorSet sets[6]={0},tbl=VK_NULL_HANDLE;uint32_t dofs[6][96];
SELECTION
    (void)sets;return tbl;
}
static VkImageView view(VkDescriptorSet s,int binding,int element){return captured[(uintptr_t)s][binding][element].imageView;}
int main(int argc,char **argv){
 assert(argc==2);int mode=atoi(argv[1]);unsetenv("DM_VK_POOL_PERSIST");unsetenv("DM_VK_DPX_REUSE");
 if(mode==15){
  // Exhaustion may recur for every draw. Patching must follow the submission
  // cache, and a donor miss must use that same set for the complete fill.
  exhausted=1;
  VkDescriptorSet a=tbl_set(0,NULL,17);
  assert(allocs==1&&patch_calls==1&&view(a,3,1)==H(VkImageView,10001));
  for(int i=0;i<100;i++)assert(tbl_set(0,NULL,17)==a);
  assert(allocs==1&&patch_calls==1&&g_tbl_hits==100);
  g_tex_gen++;patch_ok=1;VkDescriptorSet b=tbl_set(0,NULL,17);
  assert(a!=b&&allocs==2&&patch_calls==2&&!writes[(uintptr_t)b]);
  for(int i=0;i<100;i++)assert(tbl_set(0,NULL,17)==b);
  assert(allocs==2&&patch_calls==2&&g_tbl_hits==200);
  return 0;
 }
 if(mode==14){
  // DM_VK_POOL_MARK: an ID no shader has read gets no first use (the dummy); one with an image keeps it, uncounted as drawn; its first read makes a new set
  pool_ok=1;mark_cold=2;VkDescriptorSet a=tbl_set(0,NULL,17);
  assert(view(a,3,1)==H(VkImageView,999)&&view(a,3,2)==H(VkImageView,10002)&&!cold_lookups);
  assert(tbl_set(0,NULL,17)==a);mark_cold=0;mark_seq=1;VkDescriptorSet b=tbl_set(0,NULL,17);
  assert(b!=a&&view(b,3,1)==H(VkImageView,10001));
  pool_ok=2;mark_cold=2;mark_seq=2;VkDescriptorSet c=tbl_set(0,NULL,17);assert(view(c,3,1)==H(VkImageView,10001)&&cold_lookups==1);
  return 0;
 }
 if(mode==0){
  VkDescriptorSet a=tbl_set(0,NULL,17);assert(view(a,3,1)==H(VkImageView,10001));
  assert(tbl_set(0,NULL,17)==a);
  g_pool_tex_base=64;VkDescriptorSet b=tbl_set(0,NULL,17);
  assert(b!=a&&view(b,3,1)==H(VkImageView,10065));assert(view(a,3,1)==H(VkImageView,10001));
  g_pool_samp_base=128;VkDescriptorSet c=tbl_set(0,NULL,17);assert(c!=b);
  assert(captured[(uintptr_t)c][7][1].sampler==H(VkSampler,1129));
  g_pool_tex_base=0;g_pool_samp_base=0;assert(view(tbl_set(0,NULL,17),3,1)==H(VkImageView,10001));
 }else if(mode==1){
  g_pool_samp_base=4096;VkDescriptorSet a=tbl_set(0,NULL,16);
  assert(captured[(uintptr_t)a][7][1].sampler==H(VkSampler,5097));
  assert(captured[(uintptr_t)a][7][0].sampler==vk_dummy_sampler());
 }else if(mode==2){
  dmsv_bind b[2]={{.kind=RK_TEX_UBO,.desc=RD_SAMPLED,.dim=1,.samp=RS_TEX},{.kind=RK_TEX_UBO,.desc=RD_SAMPLED,.dim=1,.flags=1,.samp=RS_TEX}};
  S.ubo[0][0]=(p_bind_buf){1,16};
  vkshader_t s={.ntbl=1,.tbl_reg=0,.tbl_off=0,.nbind=1,.tbl={1},.b=b};
  // every slot of a set is filled from the handles, so a shader reading another slot of the same handles takes the same set (one set per handle list:
  // Welcome Tour's table shaders read 1-3 slots each, and a set per slot combination bound set 0 ~30 times a frame)
  VkDescriptorSet a=tbl_set(0,&s,0);assert(view(a,1,0)==H(VkImageView,110001));
  s.tbl[0]=2;s.b=&b[1];VkDescriptorSet c=tbl_set(0,&s,0);
  assert(c==a&&view(c,1,0)==H(VkImageView,110001));
 }else if(mode==5){
  g_tracing=1;
  VkDescriptorSet a=tbl_set(0,NULL,19);uint64_t built=g_tbl_builds;
  unsigned r0=resolves[0],r1=resolves[1];
  for(int i=0;i<1024;i++)assert(tbl_set(0,NULL,19)==a);
  assert(g_tbl_builds==built&&allocs==1&&trace_notes==1025);
  assert(resolves[0]==r0&&resolves[1]==r1);
  assert(writes[(uintptr_t)a]==((1u<<3)|(1u<<4)|(1u<<7)));
  // Tracing preserves every normal invalidation and never rewrites old sets.
  g_tex_gen++;VkDescriptorSet x=tbl_set(0,NULL,19);assert(x!=a);a=x;
  g_samp_gen++;x=tbl_set(0,NULL,19);assert(x!=a);a=x;
  pool_generation++;x=tbl_set(0,NULL,19);assert(x!=a);a=x;
  g_set_epoch++;x=tbl_set(0,NULL,19);assert(x!=a);a=x;
  g_pool_tex_base++;x=tbl_set(0,NULL,19);assert(x!=a);a=x;
  g_pool_samp_base++;x=tbl_set(0,NULL,19);assert(x!=a);a=x;
  x=tbl_set(0,NULL,17);assert(x!=a);
  g_x_nosetc=1;a=tbl_set(0,NULL,17);assert(tbl_set(0,NULL,17)!=a);
  g_x_nosetc=0;
  dmsv_bind bind={.kind=RK_TEX_UBO,.desc=RD_SAMPLED,.dim=1,.samp=RS_TEX};
  vkshader_t shader={.ntbl=1,.tbl_reg=0,.nbind=1,.tbl={1},.b=&bind};
  S.ubo[0][0]=(p_bind_buf){1,16};a=tbl_set(0,&shader,0);
  assert(tbl_set(0,&shader,0)==a);input_words[0]=3;
  assert(tbl_set(0,&shader,0)!=a);
 }else if(mode==4){
  VkDescriptorSet a=tbl_set(0,NULL,17),b=tbl_set(0,NULL,19);assert(a!=b);
  uint64_t built=g_tbl_builds;
  for(int i=0;i<100;i++){
   assert(tbl_set(0,NULL,17)==a);assert(tbl_set(0,NULL,19)==b);
  }
  assert(g_tbl_builds==built); // Masks differing in high hash bits must not evict each other.
  assert(writes[(uintptr_t)a]==((1u<<3)|(1u<<7)));
  assert(writes[(uintptr_t)b]==((1u<<3)|(1u<<4)|(1u<<7)));
 }else{
 #if HAS_KINDS
  dmsv_bind b[3]={{.kind=RK_TEXP},{.kind=RK_TEXP},{.kind=RK_SAMPP}};
  vkshader_t vs={.nbind=1,.npool=1,.tbl={4},.b=b};
  vkshader_t fs={.nbind=2,.npool=2,.tbl={5,8},.b=b};
  vkshader_t gs={.nbind=1,.npool=1,.tbl={7},.b=b};
  S.sh[0]=&vs;S.sh[1]=&fs;S.sh[2]=&gs;
  unsigned poolmask=0;for(int st=0;st<3;st++)poolmask|=tbl_kinds(S.sh[st])>>TBL_SLOTS;
  assert(poolmask==27);assert(!tbl_kinds(NULL));
  VkDescriptorSet a=draw_tables(0);
  assert(writes[(uintptr_t)a]==((1u<<3)|(1u<<4)|(1u<<6)|(1u<<7)));
  assert(resolves[0]==3&&resolves[1]==3&&!resolves[2]&&!resolves[3]); // Test fixture contains2D textures.
  assert(sampler_resolves==3);
  VkDescriptorSet discarded=draw_tables(1);
  assert(writes[(uintptr_t)discarded]==((1u<<3)|(1u<<6))&&sampler_resolves==3);
  VkDescriptorSet narrow=tbl_set(0,NULL,1);assert(narrow!=a&&writes[(uintptr_t)narrow]==1u<<3);
  assert(writes[(uintptr_t)tbl_set(0,NULL,poolmask)]==writes[(uintptr_t)a]);
  g_tex_gen++;assert(tbl_set(0,NULL,poolmask)!=a);
  VkDescriptorSet old=tbl_set(0,NULL,poolmask);g_samp_gen++;assert(tbl_set(0,NULL,poolmask)!=old);
  old=tbl_set(0,NULL,poolmask);pool_generation++;assert(tbl_set(0,NULL,poolmask)!=old);
  old=tbl_set(0,NULL,poolmask);g_set_epoch++;assert(tbl_set(0,NULL,poolmask)!=old);
  old=tbl_set(0,NULL,poolmask);g_tracing=1;assert(tbl_set(0,NULL,poolmask)==old);
 #else
  assert(0&&"required-kind optimization is absent");
 #endif
 }
 if(mode>=6){
  setenv("DM_VK_POOL_PERSIST","1",1);setenv("DM_VK_DPX_REUSE","1",1);
  VkDescriptorSet a=tbl_set(0,NULL,19);uint64_t builds=g_tbl_builds;
  assert(g_tblp_bytes==sizeof(tbl_payload)+sizeof(tex_t)); // identical aliases and both pool kinds deduplicate the full source
  if(mode==6){
   completed_slot(0);content_dirty=1;
   assert(tbl_set(0,NULL,19)==a&&g_tbl_builds==builds&&g_tblp_hits==1);
   assert(refreshes==1&&dirty_uploads==1&&refreshed.last_use==91);
   assert(tbl_set(0,NULL,19)==a&&refreshes==1); // submission hit does not re-claim or rewrite
   completed_slot(1);assert(tbl_set(0,NULL,19)!=a); // another slot never gets its in-flight set
   completed_slot(0);assert(tbl_set(0,NULL,19)==a&&g_tblp_hits==2);
  }else if(mode==7){
   // Global native-view/pool/sampler changes and semantic snapshots independently refuse reuse.
   uint64_t *deps[]={&g_tex_gen,&g_samp_gen,&current_texture_seq,&current_sampler_seq};
   for(unsigned i=0;i<sizeof deps/sizeof *deps;i++){completed_slot(0);(*deps[i])++;
    VkDescriptorSet b=tbl_set(0,NULL,19);assert(b!=a);a=b;}
   completed_slot(0);pool_generation++;assert(tbl_set(0,NULL,19)!=a);
   completed_slot(0);snapshot_valid=0;builds=g_tbl_builds;tbl_set(0,NULL,19);assert(g_tbl_builds==builds+1);
  }else if(mode==8){
   // Refresh may upload CPU data and discover a changed native allocation/view. Rewrite only
   // after obtaining exclusive completed-slot ownership; old lease metadata is invalidated.
   completed_slot(0);content_dirty=1;refresh_change=1;writes[(uintptr_t)a]=0;
   uint64_t oldlease=leases[(uintptr_t)a];assert(tbl_set(0,NULL,19)==a);
   assert(g_tbl_builds==builds+1&&leases[(uintptr_t)a]!=oldlease&&g_tblp_fallbacks==1&&dirty_uploads==1);
   completed_slot(0);refresh_fail=1;writes[(uintptr_t)a]=0;
   assert(tbl_set(0,NULL,19)==a&&g_tblp_fallbacks==2);
  }else if(mode==9){
   // Exact lease prevents driver handle reuse or an intervening ordinary rewrite from
   // resurrecting the cached content. Cache eviction never changes driver ownership.
   completed_slot(0);leases[(uintptr_t)a]=++lease_clock;assert(tbl_set(0,NULL,19)!=a);
   uint64_t old=leases[(uintptr_t)a];tbl_persist_drop(&g_tblp[0]);assert(leases[(uintptr_t)a]==old);
   completed_slot(0);g_pool_tex_base=64;VkDescriptorSet b=tbl_set(0,NULL,19);assert(b!=a);
   completed_slot(0);g_pool_samp_base=128;assert(tbl_set(0,NULL,19)!=b);
  }else if(mode==10){
   // Missing contents must remain retryable even if CPU writes advance no registry generation.
   completed_slot(0);g_tex_gen++;pool_ok=0;VkDescriptorSet b=tbl_set(0,NULL,19);
   completed_slot(0);pool_ok=2;assert(tbl_set(0,NULL,19)!=b);
   completed_slot(0);g_var_now=3;builds=g_tbl_builds;tbl_set(0,NULL,19);assert(g_tbl_builds==builds+1);
  }else if(mode==11){
   // Full source identity includes content eligibility. Serial/layout fields in the real tex_t
   // correspond here to differing source bytes: one image must not hide another upload source.
   tbl_sources b={.seen={.klen=sizeof(tex_t)},.valid=1};tex_t t=texture;
   tbl_sources_add(&b,&t);tbl_sources_add(&b,&t);t.L.size++;tbl_sources_add(&b,&t);
   assert(b.n==2);b.cap=TBL_PERSIST_ENTRY_BYTES/sizeof(tex_t);b.n=b.cap;t.L.size++;
   tbl_sources_add(&b,&t);assert(!b.valid);tbl_sources_free(&b);
  }else if(mode==13){
   // Six completed submission slots, each visiting both table masks. The small fixture
   // budget holds six duplicate lists, so per-set copies thrash before the owner returns.
   for(int round=0;round<2;round++){
    for(int slot=0;slot<6;slot++){completed_slot(slot);tbl_set(0,NULL,17);tbl_set(0,NULL,19);}
    if(!round)g_tblp_hits=0;
   }
   assert(g_tblp_hits==12);
  }else if(mode==12){
   // CPU metadata eviction is bounded and does not release, rewrite, or invalidate driver sets.
   tbl_sources b={.valid=1};b.n=TBL_PERSIST_ENTRY_BYTES/sizeof(tex_t);b.v=calloc(b.n,sizeof(tex_t));assert(b.v);
   tbl_persist_key key;assert(tbl_persist_identity(&key,19));
   uint64_t token=leases[(uintptr_t)a];
   for(int i=0;i<6;i++){b.v[0].L.size=(uint64_t)i;b.hash=(uint64_t)i;VkDescriptorSet set=vk_alloc_set(vk_tbl_dsl());tbl_persist_save(&key,set,&b);assert(g_tblp_bytes<=TBL_PERSIST_BYTES);}
   assert(leases[(uintptr_t)a]==token&&used[(uintptr_t)a]);tbl_sources_free(&b);
  }
  vk_table_report();
 }
 for(unsigned i=0;i<TBL_PERSIST_ENTRIES;i++)tbl_persist_drop(&g_tblp[i]);
 return 0;
}
""".replace("DEFINITIONS", defs).replace("HELPERS", "\n".join((
        function(source, "static uint64_t mem_handle("), kinds, cache,
        function(source, "static VkDescriptorSet tbl_set(")))).replace("SELECTION", selection).replace("HAS_KINDS", str(int(bool(kinds))))


def ring_fixture(source):
    """Execute the real ring, registry snapshot and implicit sampler-version selector."""
    tex = (ROOT / "nxnative/dm/android/gfx_vk_tex.c").read_text(encoding='utf-8')
    header = (ROOT / "nxnative/dm/android/gfx_vk.h").read_text(encoding='utf-8')
    defs = header[header.index("enum { RK_SUPPORT"):header.index("_Static_assert(sizeof(dmsv_bind)")]
    start = source.index("// ---------------- the pool tables' ring")
    ring = source[start:source.index("static VkDescriptorSet tbl_set", start)]
    ring = ring.replace(function(source, "static void pool_prefetch(void) {"), "")   # (the prefetch walks the texture registry, not the ring)
    return r"""
#ifdef __clang__
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wunused-but-set-global"
#pragma clang diagnostic ignored "-Wself-assign"
#endif
#include <vulkan/vulkan_core.h>
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
DEFS
enum {TBL_SLOTS=3,POOL_TEX_SLOTS=4,POOL_B0=3,POOL_SAMP_B=7};
#define H(t,n) ((t)(uintptr_t)(n))
#define VKLOG(...) ((void)0)
typedef struct {int set_target,target;} view_t;
typedef struct {struct {int target,width,height,depth,format;} d;struct {uint64_t size;} L;} tex_t;
typedef struct {uint64_t last_use;} vkimg_t;
static struct {VkDevice dev;int turnip;} V;
static int g_pool_tex_base,g_pool_samp_base,g_pool_strict,g_pdum_lo=-1,g_pdum_hi,g_pdum_nf;
#define die(...) do { fprintf(stderr, __VA_ARGS__); abort(); } while(0)
static int g_idlog[2]={-1,-1},g_ring_cold=-1,g_ring_copy=-1,g_ring_wait=-1,g_fill_soft=-1,g_fill_soft_now,g_prof_on;
static uint64_t g_cold_hits,g_cold_turns,g_cold_dups,g_cold_spill,g_cold_max,g_ring_copies,g_ring_copy_ns,g_ring_waits,g_ring_wait_ok,g_ring_wait_ns,g_soft_waits,g_tex_frame,g_set_epoch=1,g_prof2_ns[16];
static void vk_tex_pool_read(int read){(void)read;}
static int pool_mark_real(void){return 0;}
static void vk_image_memory_soft(int on){(void)on;}
static int vk_image_memory_soft_failed(void){return 0;}
static int vk_rt_predict(const tex_t *t,const view_t *vw,VkFormat *fmt,uint32_t *samples,VkImageAspectFlags *aspect,vkimg_t **img_out){(void)t;(void)vw;(void)fmt;(void)samples;(void)aspect;if(img_out)*img_out=NULL;return 0;}
static uint32_t vk_tex_storage_h32(const tex_t *t){(void)t;return 0;}
static uint64_t seq;
uint64_t vk_fulog_seq(void){return seq;}
int vk_fulog_take(uint64_t from,uint64_t to,uint32_t *out,int max){if(to-from>(uint64_t)max)return -1;for(uint64_t i=from;i<to;i++)out[i-from]=42;return (int)(to-from);}
int mtl_wait(uint64_t fence,uint64_t timeout_ns){(void)fence;(void)timeout_ns;return 0;}

static unsigned g_pdum_kinds,g_pdum_f[16];
uint64_t g_tex_gen_why[4],g_samp_gen=2;
static uint64_t g_ring_full,g_ring_patch,g_ring_ids,g_ring_hits,g_ring_none,g_ring_ns;
static uint64_t g_ring_why[6],g_ring_full_ns,g_ring_patch_ns,g_ring_chunks,g_ring_chunk_ns;
static int g_ring_chunk=1;
static uint64_t g_tbl_overflow_saved,g_tbl_overflow_hits,g_tbl_overflow_changed;
enum { MAX_OWNED = 128 };
static int owned,fail_growth,fail_metadata;
static uint64_t job=1,last_fence=10,done=10,clock_,set_fence[MAX_OWNED+1];
uint64_t nvn_replaying_job(void){return job;}
static uint64_t tick(void){return ++clock_;}
static uint64_t mtl_last_fence(void){return last_fence;}
static uint64_t vk_fence_done(void){return done;}
static uint32_t vk_pool_gen(void){return 1;}
static int vk_pool_n(void){return 4;}
static int vk_pool_samp_n(void){return 4;}
unsigned vk_pool_kinds(void){return 1;}
static VkDescriptorSetLayout vk_tbl_dsl(void){return H(VkDescriptorSetLayout,1);}
int vk_alloc_sets_owned(VkDescriptorSetLayout l,int n,VkDescriptorSet *sets){
 assert(l==vk_tbl_dsl()&&n==(owned?1:6));
 if(owned&&fail_growth)return 0;
 assert(owned+n<=MAX_OWNED);
 for(int i=0;i<n;i++)sets[i]=H(VkDescriptorSet,++owned);
 return 1;
}
uint64_t vk_reglog_visible_end(uint64_t before){(void)before;return 5;}
uint64_t vk_reglog_head(void){return 5;}
int vk_reglog_pending(uint64_t p,uint64_t before){(void)p;(void)before;return 0;}
uint64_t vk_reglog_take(uint64_t from,uint64_t before,int *ids,int max,int *n){
 (void)before;(void)ids;(void)max;*n=0;return from;
}
static pthread_mutex_t g_rmu=PTHREAD_MUTEX_INITIALIZER;
static int g_registry_logical=1;
static uint64_t g_sregs=2,g_texture_registrations=2;
static struct {uint64_t id;int refs;uint64_t sampler_seq,texture_seq;} g_registry_jobs[]={
 {1,1,1,1},{2,1,2,2},{3,1,0,0},{4,1,1,1}};
static size_t g_registry_njobs=4;
SNAPSHOT
JOBSEQ
typedef struct {uint64_t native;} samp_par;
static samp_par params[3]={{0},{1001},{2001}};
static const samp_par *samp_at(int sid,uint64_t seq){
 (void)sid;assert(seq<=2);return &params[seq?seq:g_sregs];
}
JOBLOOKUP
static VkSampler vk_samp_by_id(int id){
 const samp_par*p=samp_job_at(id);return p?H(VkSampler,p->native+(uint64_t)id):VK_NULL_HANDLE;
}
static VkSampler vk_dummy_sampler(void){return H(VkSampler,999);}
static VkImageView vk_dummy_view(int a,int b,int c,int d,int e){
 (void)a;(void)b;(void)c;(void)d;(void)e;return H(VkImageView,999);
}
static int vk_samp_id_max(void){return 3;}
static int vk_tex_id_max(void){return 3;}
static tex_t texture={.d={1,16,16,1,122},.L={4}};
static vkimg_t image,*g_desc_im=&image;
static int vk_tex_by_id(int id,const view_t **view,const tex_t **t){(void)id;*view=NULL;*t=&texture;return 1;}
static int view_num(const tex_t*t,const view_t*v){(void)t;(void)v;return 0;}
static int ring_pool_ok=2;static int vk_tex_pool_ok(const tex_t*t){(void)t;return ring_pool_ok;}
// the pool read marks (DM_VK_POOL_MARK): unread pool indices (mark_cold bits) and the log of IDs that began to be read (mark_ids, mark_seq of them)
static unsigned mark_cold,cold_lookups;static uint64_t mark_seq;static int mark_ids[8];
static uint64_t pool_mark_gen(void){return mark_seq;}
static int pool_mark_warm(int k){return !(mark_cold>>k&1);}
static int mark_on;static int pool_mark_ready(void){return mark_on;}
static int pool_mark_take(uint64_t from,uint64_t to,int *tids,int *n,int cap){assert(to<=8);for(uint64_t s=from;s<to;s++){if(*n>=cap)return -1;tids[(*n)++]=mark_ids[s];}return 0;}
static void vk_tex_pool_cold(int on){cold_lookups+=(unsigned)on;}
static int pool_mark_write(VkDescriptorSet s,VkWriteDescriptorSet *w){(void)s;(void)w;return 0;}
static void vk_tex_pool_fill(int on){(void)on;}
static pthread_mutex_t g_view_mu=PTHREAD_MUTEX_INITIALIZER;
DROPLOG
static void drop(const void *im){ // as vk_tex_view_drop_all logs an image whose views went
 pthread_mutex_lock(&g_view_mu);g_droplog[g_droplog_seq%DROPLOG_N]=im;__atomic_store_n(&g_droplog_seq,g_droplog_seq+1,__ATOMIC_RELEASE);pthread_mutex_unlock(&g_view_mu);
}
MEMHANDLE
static void tex_desc_for(int st,const dmsv_bind*b,uint64_t h,VkDescriptorImageInfo*d,int x){
 (void)st;(void)b;(void)x;uint64_t t,s;assert(vk_registry_snapshot(&t,&s));
 *d=(VkDescriptorImageInfo){0,H(VkImageView,10000+t*100+(h&0xfffff)),VK_IMAGE_LAYOUT_GENERAL};
}
static VkDescriptorImageInfo captured[MAX_OWNED+1][8][4];
static int transient;
static VkDescriptorSet vk_alloc_set(VkDescriptorSetLayout l){
 assert(l==vk_tbl_dsl()&&transient<2);return H(VkDescriptorSet,7+transient++);
}
static unsigned updates,sampler_updates,image_updates;
static void mock_update(VkDevice dev,uint32_t n,const VkWriteDescriptorSet*w,uint32_t nc,const VkCopyDescriptorSet*c){
 (void)dev;updates++;
 for(unsigned i=0;i<nc;i++){
  uintptr_t src=(uintptr_t)c[i].srcSet,dst=(uintptr_t)c[i].dstSet;
  assert(src&&src<=(uintptr_t)owned&&dst&&dst<=(uintptr_t)(owned+transient)&&src!=dst&&set_fence[dst]<=done);
  assert(c[i].srcBinding==c[i].dstBinding&&c[i].dstBinding<8&&c[i].descriptorCount<=4);
  memcpy(captured[dst][c[i].dstBinding],captured[src][c[i].srcBinding],c[i].descriptorCount*sizeof(VkDescriptorImageInfo));
 }
 for(unsigned i=0;i<n;i++){
  uintptr_t id=(uintptr_t)w[i].dstSet;assert(id>0&&id<=(uintptr_t)(owned+transient));
  assert(set_fence[id]<=done); // Never mutate a pending or recording draw's set.
  assert(w[i].dstBinding<8&&w[i].dstArrayElement+w[i].descriptorCount<=4);
  memcpy(&captured[id][w[i].dstBinding][w[i].dstArrayElement],w[i].pImageInfo,w[i].descriptorCount*sizeof(VkDescriptorImageInfo));
  if(w[i].dstBinding==7)sampler_updates++;else image_updates++;
 }
}
#define vkUpdateDescriptorSets mock_update
void vk_dq_update_unbound(VkDevice d,uint32_t nw,const VkWriteDescriptorSet *w,uint32_t nc,const VkCopyDescriptorSet *c){vkUpdateDescriptorSets(d,nw,w,nc,c);}
static void *slot_malloc(size_t bytes){return fail_metadata?NULL:malloc(bytes);}
#define malloc slot_malloc
RING
#undef malloc
static VkDescriptorSet take(void){VkDescriptorSet s=tbl_ring(0,17);if(s)set_fence[(uintptr_t)s]=last_fence+1;return s;}
static uintptr_t sampler(VkDescriptorSet s){return(uintptr_t)captured[(uintptr_t)s][7][1].sampler;}
static uintptr_t img(VkDescriptorSet s){return(uintptr_t)captured[(uintptr_t)s][3][1].imageView;}
static void next(uint64_t nextjob){done=++last_fence;job=nextjob;}
int main(int argc,char **argv){ setenv("DM_VK_RING_MAX","6",1);
 assert(argc==2);int mode=atoi(argv[1]);
 if(mode==38){
  unsetenv("DM_VK_RING_MAX");
  for(int i=0;i<12;i++){g_samp_gen++;assert(take());}
  assert(g_ring_n==12&&owned==12);
  fail_metadata=1;g_samp_gen++;assert(!take()&&owned==12&&g_ring_n==12);
  fail_metadata=0;assert((uintptr_t)take()==13&&owned==13);
  for(int i=0;i<12;i++)assert(img(g_ring[i].set)==10101);
 }else if(mode>=35){
  setenv("DM_VK_RING_PENDING","1",1);
  ring_pool_ok=0;
  VkDescriptorSet a=take();ring_slot *r=&g_ring[0];
  assert(a&&r->npend==3);
  int id=r->pend[--r->npend];r->pb[id]=0;
  ring_cpend(r,id,mode==35?42:298);
  seq=mode==37?129:1;g_tex_gen_why[1]++;
  VkDescriptorSet b=take();assert(b);
  if(mode==36)assert(b==a&&r->fupos==seq&&r->ncp==1);
  else assert(b!=a&&r->fupos==0);
 }else if(mode>=32){
  if(mode==32)unsetenv("DM_VK_RING_MAX");
  else setenv("DM_VK_RING_MAX",mode==33?"0":"100",1);
  for(int i=0;i<100;i++){
   g_samp_gen++; VkDescriptorSet a=take();
   assert((uintptr_t)a==(uintptr_t)i+1&&take()==a);
   assert(owned==(i<6?6:i+1)&&g_ring_n==owned&&g_ring_cap>=owned);
  }
  fail_growth=1;g_samp_gen++;assert(!take()&&g_ring_n==100&&g_ring_none==1);
  for(int i=0;i<100;i++){
   VkDescriptorSet a=g_ring[i].set;
   assert((uintptr_t)a==(uintptr_t)i+1&&img(a)==10101&&sampler(a)==1002);
  }
  fail_growth=0;
  if(mode==34)assert(!take()&&owned==100);
  else assert((uintptr_t)take()==101&&owned==101);
  int peak=owned;next(2);VkDescriptorSet b=take();
  assert(b&&sampler(b)==2002&&owned==peak);
 }else if(mode>=23){
  if(mode!=24)setenv("DM_VK_RING_PENDING","1",1);
  ring_pool_ok=0;
  VkDescriptorSet a=take(); assert(a&&img(a)==999&&g_ring[0].npend==3);
  unsigned u=updates;
  g_tex_gen_why[1]++;
  if(mode==23){
   assert(take()==a&&updates==u&&g_ring[0].npend==3);
   ring_pool_ok=2;g_tex_gen_why[1]++;
   VkDescriptorSet b=take();assert(b&&b!=a&&img(b)==10101&&img(a)==999);
  }else{
   if(mode==25){mark_ids[mark_seq++]=1;}
   if(mode==26){g_samp_gen++;}
   if(mode==27){drop(&image);}
   if(mode==28){job=4;}
   if(mode==29){ring_pool_ok=1;}
   if(mode==30){g_ring_cold=0;}
   if(mode==31){ring_img_set(&g_ring[0],1,1,&image);}
   VkDescriptorSet b=take(); assert(b&&b!=a&&updates>u&&img(a)==999);
  }
 }else if(mode>=15){
  // Grow only on demand at one recording fence. Each still-live draw
  // needs its own set. Exhaustion must leave all earlier writes intact.
  const char *limits[]={"20","24","32","40","48","99","1","48"};
  const int expected[]={20,24,32,40,48,99,6,6};
  int k=mode-15;assert(k<8);
  if(limits[k])setenv("DM_VK_RING_MAX",limits[k],1);else unsetenv("DM_VK_RING_MAX");
  fail_growth=k==7;
  for(int i=0;i<expected[k];i++){
   g_samp_gen++;VkDescriptorSet s=take();
   assert((uintptr_t)s==(uintptr_t)i+1&&img(s)==10101);
   assert(owned==(i<6?6:i+1)&&g_ring_n==owned&&take()==s);
  }
  g_samp_gen++;assert(!take()&&g_ring_none==1&&g_ring_n==expected[k]);
  assert(g_ring_grown==(unsigned)(owned-6)&&!transient);
  next(2);VkDescriptorSet reused=take();
  assert(reused&&sampler(reused)==2002&&owned==expected[k]&&g_ring_n==owned);
 }else if(mode==0){
  // Both registrations already exist globally before the older job replays.
  // Its set is then selected again after completion for the newer job.
  VkDescriptorSet a=take();assert(sampler(a)==1002&&g_samp_gen==2);
  next(2);VkDescriptorSet b=take();assert(a==b&&sampler(b)==2002);
  assert(sampler_updates==2&&g_ring_full==1&&g_ring_patch==1);
 }else if(mode==1){
  VkDescriptorSet a=take();unsigned n=updates;assert(take()==a&&updates==n);
  // A distinct snapshot cannot fast-hit or mutate the still-recording set.
  job=2;VkDescriptorSet b=take();assert(a!=b&&sampler(a)==1002&&sampler(b)==2002);
 }else if(mode==2){
  job=2;VkDescriptorSet a=take();assert(img(a)==10201);
  next(1);assert(take()==a&&img(a)==10101&&sampler(a)==1002&&g_ring_full==2);
 }else if(mode==3){
  VkDescriptorSet a=take();next(3);assert(take()==a&&sampler(a)==999);
 }else if(mode==4){
  job=99;assert(!take()&&!updates); // Missing snapshot falls back, never assumes latest.
 }else if(mode==5){
  // Six pending sets exhaust the ring, then only the completed first slot is eligible.
  VkDescriptorSet a=take();for(int i=0;i<5;i++){last_fence++;assert(take());}
  last_fence++;assert(!take());done=11;assert(take()==a);
 }else if(mode==6){
  job=0;VkDescriptorSet a=take();assert(img(a)==10201);
  next(1);assert(take()==a&&img(a)==10101&&g_ring_full==2);
 }else if(mode==7){
  VkDescriptorSet a=take();g_samp_gen++;next(1);
  assert(take()==a&&sampler(a)==1002&&sampler_updates==2);
 }else if(mode==9){
  // An image whose views went: the set that holds it is not reused as it is; its IDs are written again (a patch),
  // and more drops than the log holds rewrite the set whole.
  VkDescriptorSet a=take();unsigned fulls=g_ring_full,patches=g_ring_patch,iu=image_updates,u=updates;
  assert(take()==a&&updates==u); // unchanged: a fast hit
  next(1);assert(take()==a&&image_updates==iu&&g_ring_patch==patches+1);patches=g_ring_patch;
  drop(&image);next(1);assert(take()==a&&g_ring_full==fulls&&g_ring_patch==patches+1&&image_updates>iu);
  for(int i=0;i<=DROPLOG_N;i++)drop(&image);
  next(1);assert(take()==a&&g_ring_full==fulls+1);
 }else if(mode==8){
  VkDescriptorSet a=take();next(4);assert(take()==a&&sampler(a)==1002);
  assert(sampler_updates==1&&g_ring_patch==1);
 }else if(mode==10){
  // DM_VK_POOL_MARK: an ID no shader has read gets no first use (the dummy) and waits in no retry list; its first read (the log) has the next patch write it
  ring_pool_ok=1;mark_cold=2;VkDescriptorSet a=take();ring_slot *r=&g_ring[(uintptr_t)a-1];assert(img(a)==999&&!r->npend);
  unsigned iu=image_updates;next(1);assert(take()==a&&image_updates==iu);
  mark_cold=0;mark_ids[0]=1;mark_seq=1;next(1);assert(take()==a&&img(a)==10101&&image_updates>iu&&g_ring_full==1);
  iu=image_updates;assert(take()==a&&image_updates==iu); // (a hit: the log is taken)
 }else if(mode==11){
  // an unread ID's image stays bound, but the fill does not count it as drawn
  mark_cold=2;VkDescriptorSet a=take();assert(img(a)==10101&&cold_lookups==1);
 }else if(mode==14){
  // A true first use in a still-recording job must replace a waiting dummy
  // in the new set only, even though the sampler and pool did not change.
  setenv("DM_VK_RING_PATCH","1",1);ring_pool_ok=0;
  VkDescriptorSet a=take();assert(img(a)==999);
  for(int i=1;i<6;i++){g_tex_gen_why[1]++;assert(take());}
  ring_pool_ok=2;g_tex_gen_why[1]++;assert(!take()&&transient==0);
  tbl_overflow_identity before;assert(tbl_overflow_identity_get(&before));
  VkDescriptorSet b=vk_alloc_set(vk_tbl_dsl());
  assert(tbl_patch_fresh(0,17,b,&before));
  assert(img(b)==10101&&img(a)==999&&sampler(a)==sampler(b)&&g_ring_full==1);
  assert(g_ring_n==6&&g_ring_none==1&&transient==1);
 }else if(mode==13){
  setenv("DM_VK_RING_PATCH","1",1);
  VkDescriptorSet a=take();
  for(int i=1;i<6;i++){g_samp_gen++;assert(take());}
  // Six immutable versions at one recording fence. A seventh must copy
  // texture descriptors and patch the new job's sampler in its own set.
  tbl_overflow_identity before;
  job=2;assert(!take()&&transient==0&&tbl_overflow_identity_get(&before));
  VkDescriptorSet b=vk_alloc_set(vk_tbl_dsl());
  assert(tbl_patch_fresh(0,17,b,&before));set_fence[7]=last_fence+1;
  tbl_overflow_save(b,17,&before,0);
  assert((uintptr_t)b==7&&img(b)==10101&&sampler(b)==2002);
  assert(g_ring_cur==-1&&g_tbl_overflow.slot.set==b&&g_tbl_overflow.slot.valid);
  assert(img(a)==10101&&sampler(a)==1002&&g_ring_full==1);
  job=4;g_samp_gen++;assert(!take()&&transient==1&&tbl_overflow_identity_get(&before));
  VkDescriptorSet c=vk_alloc_set(vk_tbl_dsl());
  assert(tbl_patch_fresh(0,17,c,&before));
  assert((uintptr_t)c==8&&sampler(c)==1002&&img(c)==10101&&sampler(b)==2002);
  assert(g_ring_n==6&&g_ring_none==2&&transient==2);
  g_pool_tex_base++;assert(!take()&&tbl_overflow_identity_get(&before));
  unsigned prior=updates;assert(!tbl_patch_fresh(0,17,c,&before)); // no compatible source
  assert(updates==prior&&transient==2);
 }else if(mode==12){
  // DM_VK_POOL_MARK: when all ring sets are still referenced, never reuse a stale marked set; fall back to NULL for a fresh canonical table.
  mark_on=1;VkDescriptorSet a=NULL;for(int i=0;i<6;i++){last_fence++;assert((a=take()));}
  (void)a;
  g_samp_gen++;assert(!take()&&g_ring_stale==0&&g_ring_none==1);
  job=0;assert(!take()&&g_ring_stale==0&&g_ring_none==2);
  job=1;g_samp_gen++;g_pool_tex_base=1;assert(!take()&&g_ring_stale==0&&g_ring_none==3);
 }
 for(int i=0;i<g_ring_n;i++){
  ring_slot *r=&g_ring[i];
  free(r->img);free(r->itid);free(r->pend);free(r->cp);free(r->kpos);
  free(r->pb);free(r->cb);free(r->ch);
 }
 if(g_ring!=g_ring_initial)free(g_ring);
 return 0;
}
""".replace("DEFS", defs).replace("SNAPSHOT", function(tex, "int vk_registry_snapshot(")).replace(
        "JOBSEQ", function(tex, "static int registry_job_sampler_seq(")).replace(
        "JOBLOOKUP", function(tex, "static const samp_par *samp_job_at(int sid) {")).replace(
        "MEMHANDLE", function(source, "static uint64_t mem_handle(")).replace("\nRING\n", "\n" + ring + "\n").replace(
        "\nDROPLOG\n", "\n" + tex[tex.index("enum { DROPLOG_N"):tex.index("static void vk_tex_view_drop_all(", tex.index("enum { DROPLOG_N"))] + "\n")


class PoolTables(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "a host C compiler is required")
    @unittest.skipUnless(host_cc.posix() and host_cc.sanitizers(), 'a POSIX host C compiler with ASan and UBSan is required (MinGW has no setenv, libasan or libubsan)')
    def test_real_table_construction_and_previous_regressions(self):
        source = (ROOT / SOURCE).read_text(encoding='utf-8')
        target = ROOT / "target/tests"
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pool-tables-", dir=target) as folder:
            folder = Path(folder)
            def compile_one(text, name):
                c, exe = folder / (name + ".c"), folder / name
                c.write_text(fixture(text), encoding='utf-8')
                subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                                "-Wno-misleading-indentation", "-Wno-unused-variable", "-Wno-unused-function", "-fsanitize=address,undefined",
                                "-I" + str(ROOT / "nxnative/dm/third_party/vulkan-headers/include"),
                                "-I" + str(ROOT / "nxnative/dm/gfx/nvn"),
                                str(c), "-o", str(exe)], check=True)
                return exe
            exe = compile_one(source, "candidate")
            for mode in list(range(13)) + [14, 15]:
                subprocess.run([str(exe), str(mode)], check=True, timeout=15)
            bounded = source.replace("TBL_PERSIST_BYTES = 32 << 20", "TBL_PERSIST_BYTES = 6 * sizeof(tex_t)")
            exe = compile_one(bounded, "six-slots")
            subprocess.run([str(exe), "13"], check=True, timeout=15)
            # Restoring per-set payload copies reproduces the zero-hit bounded working set.
            unshared = bounded.replace("if (candidate && candidate->hash", "if (0 && candidate && candidate->hash", 1)
            self.assertNotEqual(unshared, bounded)
            exe = compile_one(unshared, "per-set-payloads")
            result = subprocess.run([str(exe), "13"], capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)

    @unittest.skipUnless(shutil.which("cc"), "a host C compiler is required")
    @unittest.skipUnless(host_cc.sanitizers(), 'a host C compiler with ASan and UBSan is required (MinGW has neither)')
    def test_ring_historical_snapshots_and_completed_set_ownership(self):
        source = (ROOT / SOURCE).read_text(encoding='utf-8')
        target = ROOT / "target/tests"
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pool-ring-", dir=target) as folder:
            folder = Path(folder)
            def compile_one(text, name):
                c, exe = folder / (name + ".c"), folder / name
                c.write_text(ring_fixture(text), encoding='utf-8')
                subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                                "-Wno-misleading-indentation", "-Wno-unused-variable", "-Wno-unused-function", "-Wno-unused-parameter", "-pthread",
                                "-fsanitize=address,undefined",
                                "-I" + str(ROOT / "nxnative/dm/third_party/vulkan-headers/include"),
                                str(c), "-o", str(exe)], check=True)
                return exe
            exe = compile_one(source, "candidate")
            for mode in range(39):
                subprocess.run([str(exe), str(mode)], check=True, timeout=15)
            # Recreate the previous global-generation-only hit/update predicates.
            previous = source.replace(" && r->sampseq == sampseq", "").replace(
                " || r->sampseq != sampseq", "")
            self.assertNotEqual(previous, source)
            old = compile_one(previous, "global-generation-only")
            self.assertNotEqual(subprocess.run([str(old), "0"], capture_output=True, timeout=15).returncode, 0)
            previous = source.replace("r->jobpos = jp;", "r->jobpos = jp == UINT64_MAX ? r->jobpos : jp;")
            self.assertNotEqual(previous, source)
            old = compile_one(previous, "latest-position-not-recorded")
            self.assertNotEqual(subprocess.run([str(old), "6"], capture_output=True, timeout=15).returncode, 0)

    def test_all_active_raster_stages_and_mesh_contract(self):
        source = (ROOT / SOURCE).read_text(encoding='utf-8')
        draw = function(source, "static int prepare_draw(")
        self.assertIn("poolmask |= tbl_kinds(S.sh[st]) >> TBL_SLOTS", draw)
        self.assertIn("st < 3", draw)
        self.assertIn("!(st == 1 && k.raster_discard)", draw)
        self.assertIn("tbl_set(ts ? tst : 0, ts, poolmask)", draw)
        mesh = function(source, "static void mesh_draw(const p_draw *d) {")   # the batches of a draw: each prepares its draw like any other
        self.assertIn("mesh_draw_one(d, b)", mesh)
        self.assertIn("prepare_draw(prim, 1)", function(source, "static void mesh_draw_one(const p_draw *d, uint32_t batch) {"))
        shader = (ROOT / "nxnative/dm/android/gfx_vk_shader.c").read_text(encoding='utf-8')
        self.assertIn('stage > 4) pfail = "a compute kernel has no pool table set"', shader)


if __name__ == "__main__":
    unittest.main()
