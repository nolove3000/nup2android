/* External resource callbacks are deterministic; all descriptor collection,
 * memo lookup, storage normalization and fast-path logic are production source. */
#define VK_NO_PROTOTYPES
#define VK_USE_64_BIT_PTR_DEFINES 0
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>
#include "nvn_obj.h"
#include "gfx_vk_slot.h"
#define VKLOG(...) ((void)0)
#define VKRED_ONCE(...) ((void)0)
#define die(...) do{fprintf(stderr,__VA_ARGS__);abort();}while(0)
#define DM_GAME_TEX_DYN_SLOTS 0
#define SB_ALIGN 256
#define VK_NSETS 4
enum {TBL_SLOTS=3};
typedef struct vkimg {uint64_t identity;} vkimg_t;
typedef struct {vkimg_t *im;uint32_t level,layer;} stimg_t;
/* PRODUCTION INSERT */
static struct {VkDevice dev;VkPhysicalDeviceProperties props;int turnip,tu_x_ubos,nat_on,tu_gs_once;uint32_t(*tu_x_bind_offsets)(VkCommandBuffer,VkPipelineLayout,uint32_t,uint32_t,const VkDescriptorSet*,uint32_t,const uint32_t*);} V;
static uint64_t g_set_epoch=1,g_ubd_gen=1,g_tex_gen=1,g_samp_gen=1;
static uint32_t g_draw_binst, pool_generation=1;
static uint32_t vk_pool_gen(void){return pool_generation;}
static int g_buffer_memo=1,g_x_nodrvc,g_tracing,g_var_now,g_x_nobc;
static uint64_t g_tex_frame;static int quiet=1,drift;
static int lane_quiet(void){return quiet;}
static uint64_t g_num_um,g_num_im;
static VkDescriptorBufferInfo g_draw_claim;
static uint64_t resource_calls, collected_sets, bound_sets,test_stage_set_calls,test_set_memo_get_calls;
static uint64_t g_cmd_gen=1,g_fd_n[12],g_fd_brk[64];static int g_bc_stale,g_sub_pass=1;
static struct {VkPipelineLayout lay;uint64_t gen;uint32_t nsets,ndofs;VkDescriptorSet tbl,sets[VK_NSETS];uint32_t dofs[288];} g_bc;
static struct {uint32_t first,nsets,ndofs;VkDescriptorSet sets[VK_NSETS];uint32_t dofs[288];} last_bind;
static void vkCmdBindDescriptorSets(VkCommandBuffer cb,VkPipelineBindPoint bp,VkPipelineLayout l,uint32_t first,uint32_t n,const VkDescriptorSet *s,uint32_t nd,const uint32_t *o){
 (void)cb;assert(bp==VK_PIPELINE_BIND_POINT_GRAPHICS&&l==g_bc.lay&&first+n<=VK_NSETS&&nd<=288);
 bound_sets++;last_bind.first=first;last_bind.nsets=n;last_bind.ndofs=nd;memcpy(last_bind.sets,s,n*sizeof*s);memcpy(last_bind.dofs,o,nd*sizeof*o);
}

static struct {VkCommandBuffer cb;void(*fn)(VkCommandBuffer,const void*);union{uint64_t align;unsigned char bytes[2048];}data;} dq_queue[8];
static unsigned dq_count,dq_delay,dq_calls,offset_result,offset_calls,event_n,events[8];
static int vk_dq_active(void){return dq_delay!=0;}
void vk_dq_call(VkCommandBuffer cb,void(*fn)(VkCommandBuffer,const void*),const void*arg,uint32_t size){
 dq_calls++;assert(size<=sizeof dq_queue[0].data.bytes);
 if(!dq_delay){fn(cb,arg);return;}
 assert(dq_count<8);dq_queue[dq_count].cb=cb;dq_queue[dq_count].fn=fn;memcpy(dq_queue[dq_count].data.bytes,arg,size);dq_count++;
}
static void dq_flush(void){for(unsigned i=0;i<dq_count;i++)dq_queue[i].fn(dq_queue[i].cb,dq_queue[i].data.bytes);dq_count=0;}
static uint32_t offset_driver(VkCommandBuffer cb,VkPipelineLayout l,uint32_t first,uint32_t n,const VkDescriptorSet*s,uint32_t nd,const uint32_t*o){
 offset_calls++;events[event_n++]=1;vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_GRAPHICS,l,first,n,s,nd,o);return offset_result;
}
static void queued_xubo(VkCommandBuffer cb,const void*arg){(void)cb;(void)arg;events[event_n++]=2;}
static VkBuffer vk_zero_buffer(void){return 1;}
static VkDescriptorBufferInfo resources[3][96];
static void cbuf_desc(int st,const vkshader_t *s,const dmsv_bind *b,VkDescriptorBufferInfo *d){(void)s;resource_calls++;*d=resources[st][b->binding];if(drift){pool_generation++;drift=0;}}
static void sbuf_desc(int st,const dmsv_bind *b,VkDescriptorBufferInfo *d){resource_calls++;*d=resources[st][b->binding];if(drift){pool_generation++;drift=0;}}
static void drv_shared(int st,int bank,VkBuffer *b,VkDeviceSize *o,int dyn){(void)bank;(void)dyn;resource_calls++;*b=resources[st][90].buffer;*o=resources[st][90].offset;}
static uint64_t tick(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
typedef struct {uint64_t eligible,memo,collected,collect_ns,hash_ns,hits,fresh,new_ns;} set_profile_t;
static set_profile_t *set_profile_row(int st,vkshader_t *s){(void)st;(void)s;return NULL;}
static int readback;
static int vk_readback_ranges(void){return readback;}
static void vk_readback_unknown(void){readback++;}
static int g_mrt_active,g_fs_buffer_collect,g_x_nosetmemo,g_x_nosetc,g_ubolog_key,g_td_off=-1,g_x_setverify;
static int g_cs_buffer_collect,g_gmem_log,g_x_tracepass=-1,g_up_native_trace,g_native_compiling;
static uint32_t g_x_nosetc_bits;
static uint64_t g_tex_sseq,g_ns_set_build,g_ns_set_hash,g_ns_set_new,g_set_hits,g_set_new;
enum {SETC=64};
static struct {uint64_t epoch,h;VkDescriptorSetLayout l;VkDescriptorSet set;} g_setc[SETC];
static int g_coll_st=-1,g_stn[3];
static stimg_t g_stimg[3][32];
static vkimg_t *g_desc_im;
typedef struct {VkBuffer b;VkDeviceSize off,len;} mesh_buf;
static struct {mesh_buf ctl,taskout,launch,vtx,idx;} g_mesh;
static void light_diag_support(int st,vkshader_t *s,VkDescriptorBufferInfo *d){(void)s;*d=resources[st][91];}
static void mrt_support(int st,vkshader_t *s,VkDescriptorBufferInfo *d){(void)st;(void)s;(void)d;}
static void vk_shader_c1(vkshader_t *s,VkBuffer *b,VkDeviceSize *o,VkDeviceSize *n){*b=s->c1_buf;*o=s->c1_off;*n=s->c1_len;}
static uint8_t scratch[4096];
static void *vk_scratch(VkDeviceSize n,VkDeviceSize al,VkBuffer *b,VkDeviceSize *o){(void)al;assert(n<=sizeof scratch);*b=99;*o=0;return scratch;}
static void drv_segment(int st,int bank,void *p,int dyn){(void)st;(void)bank;(void)p;(void)dyn;abort();}
static VkBuffer vk_gmem_map(VkDeviceSize *n){*n=4096;return 88;}
static VkBuffer vk_gmem_log_disabled(void){return 89;}
static uint64_t mem_handle(uint64_t v){return v;}
static uint32_t ubo_word(int st,int r,int off){(void)st;(void)r;(void)off;abort();}
static uint64_t c2_handle(int st,int off){(void)st;(void)off;abort();}
static VkDescriptorImageInfo image_descriptors[3][96];
static int image_numbers[3][96];
static int tex_desc_for(int st,const dmsv_bind *b,uint64_t h,VkDescriptorImageInfo *d,int storage){(void)h;(void)storage;resource_calls++;*d=image_descriptors[st][b->binding];return image_numbers[st][b->binding];}
static void nc_observe_texture(int st,const dmsv_bind*b,uint64_t h,const VkDescriptorImageInfo*d,int n){(void)st;(void)b;(void)h;(void)d;(void)n;}
static void fs_trace_texture_note(int st,const dmsv_bind*b,uint64_t h,const VkDescriptorImageInfo*d,vkimg_t*im){(void)st;(void)b;(void)h;(void)d;(void)im;}
static VkSampler samp_dynamic_slot(int st,int k,int dyn){(void)st;(void)k;(void)dyn;return 0;}
static VkSampler vk_dummy_sampler(void){return 77;}
static VkImageView vk_dummy_view(int a,int b,int c,int d,int e){(void)a;(void)b;(void)c;(void)d;(void)e;return 78;}
static vkimg_t *vk_tex_by_id(int id,const view_t **v,const tex_t **t){(void)id;(void)v;(void)t;return NULL;}
static int view_num(const tex_t*t,const view_t*v){(void)t;(void)v;return 0;}
static VkBufferView vk_tbuf_view(const tex_t*t,int storage){(void)t;(void)storage;return 76;}
static VkBufferView vk_dummy_tbuf(int storage){(void)storage;return 75;}
static void cs_trace_buffer_note(int st,uint64_t key,const dmsv_bind*b,const VkDescriptorBufferInfo*d){(void)st;(void)key;(void)b;(void)d;}
typedef struct {VkDescriptorType type;VkDescriptorBufferInfo buffer;VkDescriptorImageInfo image;} descriptor;
static descriptor sets[1024][96];
static uint32_t next_set=1;
static VkDescriptorSet vk_alloc_set(VkDescriptorSetLayout l){(void)l;assert(next_set<1024);collected_sets++;return next_set++;}
static void vkUpdateDescriptorSets(VkDevice dev,uint32_t n,const VkWriteDescriptorSet*w,uint32_t nc,const VkCopyDescriptorSet*c){
 (void)dev;(void)nc;(void)c;
 for(unsigned i=0;i<n;i++){assert(w[i].descriptorCount==1&&w[i].dstSet<1024&&w[i].dstBinding<96);descriptor*d=&sets[w[i].dstSet][w[i].dstBinding];d->type=w[i].descriptorType;if(w[i].pBufferInfo)d->buffer=*w[i].pBufferInfo;else if(w[i].pImageInfo)d->image=*w[i].pImageInfo;else abort();}
}
/* MEMO INSERT */

static vkshader_t shader[3];
static dmsv_bind bindings[3][96];
static void snapshot(void){
 g_fd.ok=1;g_fd.prim=4;g_fd.indexed=1;g_fd.p=123;S.bound_pipe=123;g_fd.prog=S.prog;g_fd.prog_ok=S.prog_ok;
 g_fd.gen=g_bc.gen=g_cmd_gen;g_fd.epoch=g_set_epoch;g_fd.sub_pass=g_sub_pass;g_fd.pool=pool_generation;
 g_fd.tex=g_tex_gen;g_fd.samp=g_samp_gen;g_fd.binst=g_draw_binst;
 memcpy(g_fd.sh,S.sh,sizeof S.sh);memcpy(g_fd.bind_sig,S.bind_sig,sizeof S.bind_sig);
 g_fd.push_gen=g_memo_push;g_fd.ssbo_gen=g_ssbo_gen[0]+g_ssbo_gen[1]+g_ssbo_gen[2];
 memcpy(g_fd.ssbo,S.ssbo,sizeof g_fd.ssbo);memcpy(g_fd.stage_gen,g_ssbo_gen,sizeof g_fd.stage_gen);g_fd.reads_ssbo=1;
 memcpy(g_fd.a,&S.blend,sizeof g_fd.a);memcpy(g_fd.b,&S.vp,sizeof g_fd.b);
}
static void setup(int stages){
 memset(&S,0,sizeof S);memset(&g_fd,0,sizeof g_fd);memset(&g_bc,0,sizeof g_bc);
 memset(g_smt,0,sizeof g_smt);memset(g_setc,0,sizeof g_setc);memset(sets,0,sizeof sets);
 memset(shader,0,sizeof shader);memset(resources,0,sizeof resources);
 memset(g_smcur,0,sizeof g_smcur);memset(g_smown,0,sizeof g_smown);memset(g_smsaved,0,sizeof g_smsaved);
 memset(g_stn,0,sizeof g_stn);memset(g_ubo_gen,0,sizeof g_ubo_gen);memset(g_ssbo_gen,0,sizeof g_ssbo_gen);
 memset(g_bind_gen,0,sizeof g_bind_gen);next_set=1;g_set_epoch++;g_ubd_gen++;g_tex_gen++;g_samp_gen++;
 g_fast_storage=1;g_buffer_memo=1;g_x_nosetmemo=g_x_setverify=g_x_nosetc=g_x_nodrvc=g_x_nobc=g_var_now=g_bc_stale=0;
 quiet=1;drift=0;readback=0;V.tu_x_bind_offsets=NULL;dq_delay=dq_count=dq_calls=event_n=offset_calls=0;S.pass_open=1;S.prog_ok=1;S.prog=(const prog_t*)(uintptr_t)17;
 V.turnip=1;V.tu_x_ubos=1;V.tu_gs_once=1;V.props.limits.minStorageBufferOffsetAlignment=256;
 g_bc.lay=456;g_fd.nsets=g_bc.nsets=stages+1;
 for(int st=0;st<stages;st++){
  bindings[st][0]=(dmsv_bind){.kind=RK_SUPPORT,.desc=RD_UBO,.binding=0,.count=1};
  bindings[st][1]=(dmsv_bind){.kind=RK_CBUF,.desc=RD_UBO,.binding=5,.count=1,.reg=0};
  bindings[st][2]=(dmsv_bind){.kind=RK_DRV,.desc=RD_UBO,.binding=3,.count=1,.reg=0};
  bindings[st][3]=(dmsv_bind){.kind=RK_SBUF,.desc=RD_SSBO,.binding=9,.count=1,.reg=0};
  bindings[st][4]=(dmsv_bind){.kind=RK_TEX,.desc=RD_SAMPLED,.binding=11,.count=1,.reg=0,.samp=RS_TEX};
  shader[st]=(vkshader_t){.key=(uint64_t)st+1,.stage=st,.dsl=(uint64_t)st+10,.set=st+1,.nbind=5,.b=bindings[st],.ndyn=3,.storage_images=2,.wmem=2};
  shader[st].dyn[1]=shader[st].dyn[2]=1;shader[st].dyn[3]=2;S.sh[st]=&shader[st];
  resources[st][5]=(VkDescriptorBufferInfo){10+st,256,128};
  resources[st][9]=(VkDescriptorBufferInfo){20+st,1024,257};
  resources[st][90]=(VkDescriptorBufferInfo){30+st,8192,4096};
  resources[st][91]=(VkDescriptorBufferInfo){1,0,256};
  image_descriptors[st][11]=(VkDescriptorImageInfo){77,78,VK_IMAGE_LAYOUT_GENERAL};image_numbers[st][11]=0;
  S.ssbo[st][0]=(p_bind_buf){.addr=0x100000+st*0x10000,.size=257};
  S.ubo[st][0]=(p_bind_buf){.addr=0x200000+st*0x10000,.size=128};
  g_coll_st=st;uint32_t offsets[96]={0};g_fd.sets[st+1]=g_bc.sets[st+1]=stage_set(st,&shader[st],offsets,NULL);
  g_coll_st=-1;g_smown[st]=g_smsaved[st];g_fd.k.um[st]=g_num_um;g_fd.k.im[st]=g_num_im;
  g_fd.at[st+1]=g_fd.ndofs;memcpy(g_fd.dall+g_fd.ndofs,offsets,3*sizeof(uint32_t));g_fd.ndofs+=3;
 }
 g_fd.at[stages+1]=g_fd.ndofs;g_bc.ndofs=g_fd.ndofs;memcpy(g_bc.dofs,g_fd.dall,g_fd.ndofs*4);
 snapshot();resource_calls=collected_sets=bound_sets=test_stage_set_calls=test_set_memo_get_calls=0;
}
static void change(int st){
 S.ssbo[st][0].addr+=256;g_ssbo_gen[st]++;resources[st][9].offset+=256;resources[st][90].offset+=256;
}
static void canonical(uint32_t *offsets,VkDescriptorSet *handles){
 int saved=g_x_nosetmemo;g_x_nosetmemo=1;g_fstorage_collecting=1;
 for(int st=0;st<3;st++)if(S.sh[st]){
  g_coll_st=st;handles[S.sh[st]->set]=stage_set(st,S.sh[st],offsets+g_fd.at[S.sh[st]->set],NULL);g_coll_st=-1;
 }
 g_fstorage_collecting=0;g_x_nosetmemo=saved;
}
static void check_oracle(fd_storage_plan *plan,int checked){
 uint32_t offsets[288]={0};VkDescriptorSet handles[VK_NSETS]={0};
 uint64_t calls=bound_sets;canonical(offsets,handles);
 assert(bound_sets==calls&&!memcmp(offsets,plan->dofs,g_fd.ndofs*4));
 for(int st=0;st<3;st++)if(S.sh[st]){
  int set=S.sh[st]->set;
  for(int i=0;i<S.sh[st]->nbind;i++){
   unsigned b=S.sh[st]->b[i].binding;
   assert(!memcmp(&sets[handles[set]][b],&sets[g_fd.sets[set]][b],sizeof(descriptor)));
  }
 }
 if(checked){
  uint64_t bad=g_fstorage_n[FS_BAD];fd_storage_verify(plan,g_fd.p,&g_fd.k,g_fd.nsets,handles,0,g_fd.ndofs,offsets);assert(g_fstorage_n[FS_BAD]==bad);
  offsets[0]^=256;fd_storage_verify(plan,g_fd.p,&g_fd.k,g_fd.nsets,handles,0,g_fd.ndofs,offsets);assert(g_fstorage_n[FS_BAD]==bad+1);
  offsets[0]^=256;g_fstorage_verify_hash[0]^=1;fd_storage_verify(plan,g_fd.p,&g_fd.k,g_fd.nsets,handles,0,g_fd.ndofs,offsets);assert(g_fstorage_n[FS_BAD]==bad+2);
 }
}
static void success(int stages){
 setup(stages);change(0);if(stages==3)change(2);assert(fd_same(4,1,0)==2);
 // Reusing a nonzero plan must initialize every live field without clearing
 // the unused offset tail. The oracle below checks the full active prefix.
 fd_storage_plan p;memset(&p,0xa5,sizeof p);
 assert(fd_storage_plan_make(&p));assert(!bound_sets);
 for(size_t i=g_fd.ndofs;i<sizeof p.dofs/sizeof p.dofs[0];i++)assert(p.dofs[i]==0xa5a5a5a5u);
 assert(p.stages==(stages==3?5u:1u));assert(p.lo==1&&p.hi==(stages==3?3:1));
 check_oracle(&p,0);fd_storage_apply(NULL,&p);
 assert(bound_sets==1&&last_bind.first==1&&last_bind.nsets==(unsigned)p.hi);
 assert(!memcmp(g_fd.dall,p.dofs,g_fd.ndofs*4)&&!memcmp(g_bc.dofs,p.dofs,g_fd.ndofs*4));
 assert(fd_same(4,1,0)==1&&readback>0);
}
static void refusal(void){
 fd_storage_plan p;uint64_t binds=bound_sets;uint32_t offsets[288];memcpy(offsets,g_bc.dofs,sizeof offsets);
 assert(!fd_storage_plan_make(&p));assert(bound_sets==binds&&!memcmp(offsets,g_bc.dofs,sizeof offsets));
}

static void queued_bind_tests(void){
 for(unsigned result=0;result<2;result++){
  setup(2);change(0);V.tu_x_bind_offsets=offset_driver;offset_result=result;
  fd_storage_plan p;assert(fd_storage_plan_make(&p));uint64_t old=g_fstorage_offset_direct[result];
  fd_storage_apply(NULL,&p);assert(offset_calls==1&&bound_sets==1&&!dq_calls&&!dq_count);
  assert(g_fstorage_offset_direct[result]==old+1&&last_bind.first==1&&last_bind.nsets==1&&last_bind.ndofs==3);
  assert(!memcmp(last_bind.dofs,p.dofs,3*4));
 }
 for(unsigned result=0;result<2;result++){
  setup(3);change(0);change(2);V.tu_x_bind_offsets=offset_driver;offset_result=result;dq_delay=1;
  fd_storage_plan p;assert(fd_storage_plan_make(&p));
  uint32_t want[288];VkDescriptorSet sets_want[3];memcpy(want,p.dofs,sizeof want);memcpy(sets_want,g_fd.sets+1,sizeof sets_want);
  uint64_t old=atomic_load(&g_fstorage_offset_n[result]);fd_storage_apply(NULL,&p);
  assert(!bound_sets&&!offset_calls&&dq_count==1&&atomic_load(&g_fstorage_offset_n[result])==old);
  // Poison caller-owned plan and cached handles after the queued callback was recorded.
  memset(p.dofs,0xa5,sizeof p.dofs);memset(g_fd.sets,0x5a,sizeof g_fd.sets);
  uint32_t marker=123;vk_dq_call(NULL,queued_xubo,&marker,sizeof marker);dq_flush();
  assert(bound_sets==1&&offset_calls==1&&event_n==2&&events[0]==1&&events[1]==2);
  assert(last_bind.first==1&&last_bind.nsets==3&&last_bind.ndofs==9);
  assert(!memcmp(last_bind.dofs,want,9*4)&&!memcmp(last_bind.sets,sets_want,sizeof sets_want));
  assert(atomic_load(&g_fstorage_offset_n[result])==old+1);
 }
 setup(2);change(0);fd_storage_plan p;assert(fd_storage_plan_make(&p));uint64_t old=g_fstorage_n[FS_BIND_LEGACY];
 fd_storage_apply(NULL,&p);assert(bound_sets==1&&!offset_calls&&!dq_count&&g_fstorage_n[FS_BIND_LEGACY]==old+1);
 puts("PASS offset export bridge: absent legacy bind, direct native/fallback without DQ copy, queued native/fallback each bind exactly once, delayed copied payload survives plan/handle overwrite, bind precedes queued xubo.");
}
static void tests(void){
 success(2);success(3);
 // A bind and restore changes the generation alone. A real mutation
 // in another stage must still enter the storage refresh path.
 setup(3);
 g_ssbo_gen[0]+=2;
 assert(fd_same(4,1,0)==1);
 assert(g_fd.stage_gen[0]==g_ssbo_gen[0]);
 S.ssbo[2][0].addr+=256;g_ssbo_gen[2]++;
 assert(fd_same(4,1,0)==2);
 fd_storage_plan single;
 assert(fd_storage_plan_make(&single) && single.changed==4);
 assert(g_fd.stage_gen[2]!=g_ssbo_gen[2]);
 fd_storage_apply(NULL,&single);
 assert(!memcmp(g_fd.stage_gen,g_ssbo_gen,sizeof g_fd.stage_gen));
 assert(fd_same(4,1,0)==1);
 setup(2);S.ssbo[0][0].addr+=256;g_ssbo_gen[0]++;fd_storage_plan noop;assert(fd_same(4,1,0)==2);assert(fd_storage_plan_make(&noop));assert(noop.lo<0);fd_storage_apply(NULL,&noop);assert(!bound_sets&&fd_same(4,1,0)==1);
 setup(2);g_tex_gen++;assert(fd_same(4,1,0)==0);
 setup(2);g_samp_gen++;assert(fd_same(4,1,0)==0);
 setup(2);change(0);g_fast_storage=0;assert(fd_same(4,1,0)==0);refusal();
 setup(2);change(0);S.prog_ok=0;assert(fd_same(4,1,0)==0);
 setup(2);change(0);S.bind_sig[0]++;assert(fd_same(4,1,0)==0);
 setup(2);change(0);S.blendc[0]=1;assert(fd_same(4,1,0)==0);
 setup(2);change(0);g_memo_push++;assert(fd_same(4,1,0)==0);
 setup(2);change(0);S.vp[0][0]=1;assert(fd_same(4,1,0)==0);
 setup(2);change(0);S.bound_pipe=321;assert(fd_same(4,1,0)==0);refusal();
 setup(2);change(0);g_tex_gen++;refusal();
 setup(2);change(0);g_samp_gen++;refusal();
 setup(2);change(0);pool_generation++;refusal();
 setup(2);change(0);g_set_epoch++;refusal();
 setup(2);change(0);g_bc_stale=1;refusal();
 setup(2);change(0);g_bc.dofs[0]++;refusal();
 setup(2);change(0);quiet=0;refusal();
 setup(2);change(0);shader[1].storage_images=1;refusal();
 setup(2);change(0);shader[0].gs_claim_invocations=1;refusal();
 setup(2);change(0);shader[0].ntbl=1;refusal();
 setup(2);change(0);resources[0][9].range=8193;refusal();
 setup(2);change(0);resources[0][9].buffer++;refusal();
 setup(2);change(0);resources[0][90].buffer++;refusal();
 setup(2);change(0);resources[0][9].offset=(1ull<<32)+256;refusal();
 setup(2);change(0);resources[0][9].offset=3;refusal();
 setup(2);change(0);set_memo_slot(0,&shader[0])->um=1;refusal();
 setup(2);change(0);drift=1;refusal();
 // Stage 0 resolves successfully, stage 1 refuses: canonical fallback still sees both current resources.
 setup(2);change(0);change(1);resources[1][9].buffer++;refusal();
 uint32_t offsets[288]={0};VkDescriptorSet handles[VK_NSETS]={0};canonical(offsets,handles);
 assert(offsets[0]==resources[0][90].offset&&offsets[3]==resources[1][90].offset);
 assert(sets[handles[2]][9].buffer.buffer==resources[1][9].buffer&&!bound_sets);
 // Checked mode independently recollects every active stage and detects corrupt offsets and descriptor hashes.
 setup(2);g_fast_storage=2;change(0);fd_storage_plan p;assert(fd_storage_plan_make(&p));assert(p.hash_mask==3);
 check_oracle(&p,1);
 puts("PASS actual fast-storage planner/memo/collector: canonical descriptor and offset equivalence, multi-stage ordering, unchanged-stage retention, state/epoch/resource/memo/numeric refusals, zero binds on partial failure, checked-mode negative controls.");
}

static void setup_game(int stages){
 setup(stages);
 memset(g_smt,0,sizeof g_smt);memset(g_smcur,0,sizeof g_smcur);memset(g_smown,0,sizeof g_smown);
 memset(g_smsaved,0,sizeof g_smsaved);memset(g_setc,0,sizeof g_setc);memset(sets,0,sizeof sets);next_set=1;
 g_fd.ndofs=0;memset(g_fd.at,0,sizeof g_fd.at);g_set_epoch++;
 for(int st=0;st<stages;st++){
  shader[st].key=game_keys[st];shader[st].nbind=game_nbind[st];shader[st].b=game_bindings[st];
  memset(shader[st].dyn,0,sizeof shader[st].dyn);shader[st].ndyn=0;
  for(unsigned i=0;i<game_nbind[st];i++){
   const dmsv_bind*b=&game_bindings[st][i];assert(b->binding<96&&b->count==1);
   int dyn=b->desc==RD_UBO&&(b->kind==RK_DRV||b->kind==RK_CBUF)?1:
       b->kind==RK_SBUF&&b->desc==RD_SSBO?2:0;
   shader[st].dyn[i]=dyn;shader[st].ndyn+=dyn!=0;
   resources[st][b->binding]=(VkDescriptorBufferInfo){(b->kind==RK_SBUF?20:10)+st,1024,257};
   image_descriptors[st][b->binding]=(VkDescriptorImageInfo){77,78,VK_IMAGE_LAYOUT_GENERAL};image_numbers[st][b->binding]=0;
  }
  uint32_t offsets[96]={0};g_coll_st=st;g_fd.sets[st+1]=g_bc.sets[st+1]=stage_set(st,&shader[st],offsets,NULL);g_coll_st=-1;
  g_smown[st]=g_smsaved[st];g_fd.k.um[st]=g_num_um;g_fd.k.im[st]=g_num_im;
  g_fd.at[st+1]=g_fd.ndofs;memcpy(g_fd.dall+g_fd.ndofs,offsets,shader[st].ndyn*4);g_fd.ndofs+=shader[st].ndyn;
 }
 g_fd.at[stages+1]=g_fd.ndofs;g_bc.ndofs=g_fd.ndofs;memcpy(g_bc.dofs,g_fd.dall,g_fd.ndofs*4);
 snapshot();resource_calls=collected_sets=bound_sets=test_stage_set_calls=test_set_memo_get_calls=0;
}
static void move_storage(int st,unsigned step){
 S.ssbo[st][0].addr=0x100000+st*0x10000+(step%128)*256;g_ssbo_gen[st]++;
 for(int i=0;i<S.sh[st]->nbind;i++)if(S.sh[st]->b[i].kind==RK_SBUF)
  resources[st][S.sh[st]->b[i].binding].offset=1024+(step%128)*256;
 resources[st][90].offset=8192+(step%128)*256;
}
static void game_tests(void){
 if(!have_game)return;
 for(int n=2;n<=3;n++){
  setup_game(n);for(int st=0;st<n;st++)move_storage(st,1);g_fast_storage=2;
  assert(fd_same(4,1,0)==2);fd_storage_plan p;assert(fd_storage_plan_make(&p));check_oracle(&p,1);fd_storage_apply(NULL,&p);
  assert(fd_same(4,1,0)==1);
 }
 puts("PASS game reflection: VS 02cf8a8ca2e6bbd4, FS 0021380e1ec1bb49, GS 10e32316b34bc8ff; full fresh canonical descriptor/offset equivalence (7/24/5 bindings).");
}
static void component_benchmark(void){
 const unsigned n=1000000;
 puts("COMPONENT ONLY: memo-enabled stage_set for all active stages versus storage plan+apply. Deterministic callbacks; excludes pkey/layout/pipeline/state setup, xubo, actual driver/GPU. Not whole-draw or frame timing.");
 for(int both=0;both<2;both++)for(int trial=0;trial<4;trial++){
  int mode=trial==1||trial==2;
  if(have_game)setup_game(2);else setup(2);
  uint64_t start=tick(),checksum=0;
  for(unsigned i=1;i<=n;i++){
   move_storage(0,i);if(both)move_storage(1,i);
   if(mode){
    fd_storage_plan p;assert(fd_storage_plan_make(&p));fd_storage_apply(NULL,&p);checksum+=p.dofs[0];
   }else{
    uint32_t offsets[288]={0};VkDescriptorSet handles[VK_NSETS]={0};
    for(int st=0;st<2;st++){g_coll_st=st;handles[st+1]=stage_set(st,S.sh[st],offsets+g_fd.at[st+1],NULL);g_coll_st=-1;assert(handles[st+1]==g_fd.sets[st+1]);}
    // Ordinary prepare_draw passes the complete set range to bc_sets. All sets are unchanged; at least VS offsets differ.
    vkCmdBindDescriptorSets(NULL,VK_PIPELINE_BIND_POINT_GRAPHICS,g_bc.lay,1,2,handles+1,g_fd.ndofs,offsets);
    memcpy(g_fd.dall,offsets,g_fd.ndofs*4);memcpy(g_bc.dofs,offsets,g_fd.ndofs*4);
    memcpy(g_fd.ssbo,S.ssbo,sizeof g_fd.ssbo);memcpy(g_fd.stage_gen,g_ssbo_gen,sizeof g_fd.stage_gen);g_fd.ssbo_gen=g_ssbo_gen[0]+g_ssbo_gen[1]+g_ssbo_gen[2];
    checksum+=offsets[0];
   }
  }
  printf("component shape=%s changed=%s mode=%s trial=%d n=%u ns/op=%.1f stage_set_calls=%llu memo_calls=%llu resource_callbacks=%llu descriptor_allocations=%llu bind_calls=%llu checksum=%llu\n",
   have_game?"game-reflection":"synthetic",both?"VS+FS":"VS",mode?"storage":"canonical-memo",trial,n,(double)(tick()-start)/n,
   (unsigned long long)test_stage_set_calls,(unsigned long long)test_set_memo_get_calls,(unsigned long long)resource_calls,(unsigned long long)collected_sets,(unsigned long long)bound_sets,(unsigned long long)checksum);
  assert(!collected_sets&&bound_sets==n);
 }
}

int main(int argc,char **argv){tests();game_tests();queued_bind_tests();if(argc>1&&!strcmp(argv[1],"--benchmark"))component_benchmark();return 0;}

