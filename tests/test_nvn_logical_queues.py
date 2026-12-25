"""Execute the real logical queue scheduler with ordered backend/fence mocks."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

C = r"""
#define _GNU_SOURCE
#define __ANDROID__ 1
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "nvn_obj.h"
#include "nvn_queue.h"
#include "nvn_capture.h"
static pthread_mutex_t g_sub_mu=PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_nq_enqueued;
static uint64_t g_replaying;
static _Atomic uint64_t g_nvn_ns,g_sub_wall_ns,g_cum_sub_wall_ns,g_sub_cpu_ns,g_cum_sub_cpu_ns,g_sub_instr,g_cum_sub_instr,g_cum_sub_cyc,g_cum_sub_sys_ns;
static int dm_host_work, enabled, auto_complete=1;
static _Atomic uint64_t completed,last_fence,frame_now;
static pthread_mutex_t mock_mu=PTHREAD_MUTEX_INITIALIZER;
static int markers[128], nmarkers, tex_pins, prog_pins, registry_pins;
static uint64_t replay_ids[128], seen_prog, seen_tex, present_tex;
static int nids;
static uint8_t active_ids[128];
static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (uint64_t)t.tv_sec*1000000000+t.tv_nsec; }
#ifndef __APPLE__   // macOS has it (<time.h>)
static uint64_t clock_gettime_nsec_np(clockid_t c) { struct timespec t; clock_gettime(c,&t); return (uint64_t)t.tv_sec*1000000000+t.tv_nsec; }
#endif
static int relative_wait(pthread_cond_t *cv,pthread_mutex_t *mu,const struct timespec *r) {
 struct timespec t; clock_gettime(CLOCK_REALTIME,&t); t.tv_sec+=r->tv_sec;t.tv_nsec+=r->tv_nsec;if(t.tv_nsec>=1000000000){t.tv_sec++;t.tv_nsec-=1000000000;}
 return pthread_cond_timedwait(cv,mu,&t);
}
#define pthread_cond_timedwait_relative_np relative_wait
#define pthread_setname_np(name) ((void)(name))
#define LOG(...) ((void)0)
#define die(...) do { fprintf(stderr,__VA_ARGS__); abort(); } while(0)
static uint64_t thr_sys_ns(void) { return 0; }
static void thr_counts(uint64_t *a,uint64_t *b) { *a=*b=0; }
int nvn_logical_queues_on(void) { return enabled; }
uint64_t dm_nvn_frame_count(void) { return atomic_load(&frame_now); }
static void dm_perf_replay_thread(void) {}
static void dm_perf_replay_work(uint64_t f,uint64_t a,uint64_t b) { assert(f==3 && b>=a); }
static void dm_host_mutex_lock(pthread_mutex_t *m) { pthread_mutex_lock(m); }
static void gfx_enter(void) {}
static void gfx_leave(void) {}
static void mtl_prepare(void) {}
static void mtl_sub_coalesce_bar(void) {}
void mtl_set_frame(uint64_t f) { assert(f==3); }
static void mtl_queue_activate(uint64_t s) { assert(s>=1 && s<=4); }
static void mtl_set_queue_origin_lower_left(int x) { (void)x; }
void mtl_prog_snapshot(prog_t *out,const prog_t *p) { *out=*p; prog_pins++; }
void mtl_prog_unpin(prog_t *p) { assert(p->serial); assert(prog_pins>0);prog_pins--; }
void mtl_tex_pin(uint64_t s) { assert(s);tex_pins++; }
void mtl_tex_unpin(uint64_t s) { assert(s && tex_pins>0);tex_pins--; }
void mtl_tex_snapshot(tex_t *out,const tex_t *p) { *out=*p;mtl_tex_pin(p->serial); }
void vk_registry_job_pin(uint64_t id) { assert(id<128 && !active_ids[id]);active_ids[id]=1;registry_pins++; }
void vk_registry_job_unpin(uint64_t id) { assert(id<128 && active_ids[id]);active_ids[id]=0;registry_pins--; }
int vk_event_gate_on(void) { return 0; }
void vk_event_gate_arm(volatile uint32_t *w,uint32_t m,uint32_t v) { (void)w;(void)m;(void)v; }
void vk_event_gate_wake(void) {}
static void nvn_ft_poll(void) {}
static void ft_del_drain(void) {}   // hle_nvn.c: deferred first-touch deletions (droidplay-core 7d2c4ed7c)
void nvn_cap_queue(uint64_t s,int w) { (void)s;(void)w; }
void nvn_cap_submit(int n,const uint64_t *h) { assert(n==1 && *h); }
void nvn_cap_present(const tex_t *t,const int c[4]) { (void)t;(void)c; }
static void mtl_sub_begin(void) {}
void mtl_sub_index(const uint64_t *h,int n) { (void)h;(void)n; }
void mtl_exec_rest(const uint64_t *h,int n) { assert(!h&&!n); }
static volatile uint32_t *pending_word;
static uint32_t pending_mode,pending_value;
void mtl_exec(const uint8_t *p) {
 pthread_mutex_lock(&mock_mu);
 assert(g_replaying && active_ids[g_replaying]);replay_ids[nids++]=g_replaying;
 for(;;) {
  op_hdr h;memcpy(&h,p,8);const uint8_t *a=p+8;if(h.op==OP_END)break;
  if(h.op==OP_CLEAR_COLOR) { const p_clear_color *c=(const void*)a;markers[nmarkers++]=(int)c->rgba[0]; }
  else if(h.op==OP_BIND_PROGRAM) seen_prog=((const p_bind_program*)a)->prog->serial;
  else if(h.op==OP_SET_RT) seen_tex=((const p_set_rt*)a)->color[0]->serial;
  else if(h.op==OP_SIGNAL_EVENT) { memcpy(&pending_word,a,8);memcpy(&pending_mode,a+8,4);memcpy(&pending_value,a+12,4); }
  else assert(0);
  p+=h.size;
 }
 pthread_mutex_unlock(&mock_mu);
}
static uint64_t mtl_sub_commit(void) {
 uint64_t f=atomic_fetch_add(&last_fence,1)+1;
 if(auto_complete) { if(pending_word) nvn_event_publish_gpu(pending_word,pending_mode,pending_value,f);atomic_store(&completed,f);nvn_queue_gpu_progress(); }
 pending_word=NULL;return f;
}
static uint64_t mtl_completed_fence(void) { return atomic_load(&completed); }
static int mtl_wait(uint64_t f,uint64_t timeout) {
 uint64_t start=now_ns();
 while(atomic_load(&completed)<f) { if(!timeout || now_ns()-start>=timeout) return 0;usleep(100); }
 return 1;
}
uint64_t mtl_present(const tex_t *t,double period,const int crop[4]) { (void)period;(void)crop;present_tex=t->serial;return 77; }
void mtl_present_wait(uint64_t t) { assert(t==77); }
// hle_nvn.c expands a compact record (nxnative f02d0474c); this scheduler test records canonical ones only, so an expansion would be a harness error
static size_t rec_expand(const uint8_t *rec,uint8_t *out) { (void)rec;(void)out; fprintf(stderr,"unexpected compact record\n"); abort(); }
#define NQ_TEST_LAYOUT_VECTOR 1
#include "nvn_queue.inc"

HOST_SIGNAL

// A recording's records: a control entry holds their address / 8 in 44 bits (nvn_obj.h ctl_e: every address below 2^47). A host with a 48-bit address space
// (arm64 Linux, where stacks, the heap and ASan's fake stacks lie above 2^47) gives the records memory mapped below it, as the game's command memory is
enum { CMD_BYTES = 2048, CMD_RECORDS = 64 * CMD_BYTES, CMD_ARENA = CMD_RECORDS + 4 * 65536 };
typedef struct { uint8_t *bytes;size_t n; } commands;
static uint8_t *cmd_arena(void) {
 static uint8_t *arena;if(arena)return arena;
 for(int i=0;i<16 && !arena;i++) {   // a free address below 2^47 (a hint the kernel may move: the result is checked)
  void *want=(void *)(uintptr_t)((UINT64_C(1)<<45)+(uint64_t)i*(UINT64_C(1)<<40)),*m=mmap(want,CMD_ARENA,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(m==MAP_FAILED)continue;
  if((uintptr_t)m+CMD_ARENA<=(UINT64_C(1)<<47))arena=m;else munmap(m,CMD_ARENA);
 }
 assert(arena);return arena;
}
static uint8_t *cmd_bytes(commands *c) {
 static size_t used;if(!c->bytes) { assert(used+CMD_BYTES<=CMD_RECORDS);c->bytes=cmd_arena()+used;used+=CMD_BYTES; }
 return c->bytes;
}
static void emit(commands *c,unsigned op,const void *data,size_t n) {
 cmd_bytes(c);size_t z=(n+15)&~(size_t)7;assert(c->n+z<CMD_BYTES);op_hdr h={op,(uint32_t)z};memcpy(c->bytes+c->n,&h,8);
 if(n)memcpy(c->bytes+c->n+8,data,n);c->n+=z;
}
static void mark(commands *c,int x) { p_clear_color v={.rgba={(float)x,0,0,1}};emit(c,OP_CLEAR_COLOR,&v,sizeof v); }
static void event(commands *c,unsigned op,volatile uint32_t *p,unsigned v) { struct { volatile uint32_t *p;unsigned mode,value; } a={p,0,v};emit(c,op,&a,sizeof a); }
// A handle is the recording's control list (nvn_obj.h ctl_e, nxnative f02d0474c): here one piece, its records with no END (the list's CTL_LAST ends it)
static void submit(queue_t *q,commands *c,sync_t *s) { assert(c->n);uint64_t list=ctl_e(CTL_CHUNK,c->bytes,c->n)|CTL_LAST,h=(uintptr_t)&list;nvn_queue_submit(q,1,&h);if(s)nvn_queue_fence(q,s); }
static void finish(sync_t *s) { assert(nvn_sync_wait(s,2000000000ull));nvn_sync_release(s); }
static void wait_published(sync_t *s) {
 uint64_t start=now_ns();for(;;) { pthread_mutex_lock(&nq_mu);int p=s->fenced==3&&((nq_receipt*)(uintptr_t)s->fence)->published;pthread_mutex_unlock(&nq_mu);
 if(p)return;assert(now_ns()-start<2000000000ull);usleep(100); }
}
static void retired(void) {
 // Publication can precede releasing job-owned metadata; acquiring g_sub_mu then
 // checking under nq_mu gives the worker opportunity to complete that retirement.
 for(int i=0;i<20000;i++) {
  pthread_mutex_lock(&g_sub_mu);int left=registry_pins;pthread_mutex_unlock(&g_sub_mu);if(!left)return;usleep(100);
 }assert(0);
}
static void check_lookahead(void) {
 // A link and a final chunk each end immediately before an inaccessible page.
 // Exercise both priming and steady state even at maximum lookahead.
 const size_t page=(size_t)sysconf(_SC_PAGESIZE);
 assert(page<=65536 && CMD_RECORDS%page==0);
 uint8_t *guard=cmd_arena()+CMD_RECORDS+page;
 assert(!mprotect(guard,page,PROT_NONE));
 assert(!mprotect(guard+2*page,page,PROT_NONE));
 enum { COUNT=70 };
 uint64_t *a=(uint64_t*)guard-COUNT-1,*b=(uint64_t*)(guard+2*page)-COUNT;
 commands large={0},small={0};uint64_t data[4]={0};
 for(int i=0;i<9;i++)emit(&large,OP_DRAW,data,sizeof data);
 emit(&small,OP_DRAW,data,sizeof data);
 for(int i=0;i<COUNT;i++) {
    a[i]=ctl_e(CTL_CHUNK,large.bytes,large.n);
    b[i]=ctl_e(CTL_CHUNK,small.bytes,CTL_ONE);
 }
 a[COUNT]=ctl_e(CTL_LINK,b,0);b[COUNT-1]|=CTL_LAST;
 nq_job job={0};nq_flatten(&job,(void*)a);nq_end(&job);
 nq_node *n=job.first;
 assert(n && n->closed && !n->next && n->length==COUNT*(large.n+small.n)+8);
 for(int i=0;i<COUNT;i++) {
    assert(!memcmp(n->bytes+i*large.n,large.bytes,large.n));
    assert(!memcmp(n->bytes+COUNT*large.n+i*small.n,small.bytes,small.n));
 }
 op_hdr end={OP_END,8};assert(!memcmp(n->bytes+n->length-8,&end,8));
 nq_release_bytes(n);free(n);
 assert(!mprotect(guard,page,PROT_READ|PROT_WRITE));
 assert(!mprotect(guard+2*page,page,PROT_READ|PROT_WRITE));
}
static void check_copies(void) {
 pthread_once(&nq_spare_once,nq_spare_init);
 const char *expected=getenv("TEST_EXPECT_PREFETCH");
 if(expected)assert(nq_prefetch==atoi(expected));
 // Copy whole runs across a control-list boundary, stopping at an event and a wait.
 commands c={0}, d={0}; uint64_t a[8]={0}; uint32_t word=0;
 emit(&c,OP_BIND_UBO_SMALL,a,16);emit(&c,OP_DRAW_IDX,a,40);
 event(&c,OP_SIGNAL_EVENT,&word,7);emit(&c,OP_BIND_TEX1,a,16);
 emit(&d,OP_DRAW,a,32);emit(&d,OP_BIND_VBUF1,a,16);
 size_t before=d.n;event(&d,OP_WAIT_EVENT,&word,7);size_t after=d.n;
 emit(&d,OP_BIND_UBO,a,24);emit(&d,OP_DRAW_IDX,a,40);
 uint64_t list[]={ctl_e(CTL_CHUNK,c.bytes,c.n),ctl_e(CTL_CHUNK,d.bytes,d.n)|CTL_LAST};
 nq_job j={0};nq_flatten(&j,(void*)list);nq_end(&j);
 nq_node *n=j.first,*wait=n->next,*end=wait->next;
 assert(n->signal_count==1 && n->signals[0].event==&word && n->signals[0].value==7);
 assert(n->closed && n->length==c.n+before+8 && !memcmp(n->bytes,c.bytes,c.n));
 assert(!memcmp(n->bytes+c.n,d.bytes,before));
 assert(wait->kind==NQ_EVENT && wait->event==&word && wait->value==7);
 assert(end->closed && !end->next && end->length==d.n-after+8 && !memcmp(end->bytes,d.bytes+after,d.n-after));
 for(n=j.first;n;) { nq_node *next=n->next;free(n->signals);nq_release_bytes(n);free(n);n=next; }
 // Every fast record must also pass the capture walk without rewriting any bytes.
 for(unsigned op=0;op<OP_COUNT_;++op) for(unsigned size=8;size<=64;size+=8) {
    op_hdr h={op,size}; if(!nq_plain(h))continue;
    uint64_t raw[8]={0},copy[8];memcpy(copy,raw,sizeof raw);
    assert(cap_rec_fields(op,(uint8_t*)raw,size,&nq_snapshot_ops,&j));
    assert(!memcmp(raw,copy,sizeof raw));
 }
 assert(!nq_plain((op_hdr){OP_DRAW_IDX,32}) && !nq_plain((op_hdr){OP_BIND_UBO,24}));
 assert(!nq_plain((op_hdr){OPC_DRAW,32}) && !nq_plain((op_hdr){OP_FENCE_SYNC,16}));
}
static void *exercise_spares(void *arg) {
 unsigned char data[8192];memset(data,(int)(uintptr_t)arg,sizeof data);
 for(unsigned i=0;i<100;i++) {
    nq_node n={0};for(unsigned k=0;k<16+i%26;k++) nq_bytes(&n,data,sizeof data);
    for(size_t pos=0;pos<n.length;pos+=sizeof data) assert(!memcmp(n.bytes+pos,data,sizeof data));
    nq_release_bytes(&n);
 }
 return NULL;
}
static void check_storage(void) {
 nq_node n={0};nq_grow(&n,NQ_REUSE_MIN);uint8_t *first=n.bytes;nq_release_bytes(&n);
 nq_node next={0};nq_grow(&next,NQ_REUSE_MIN);
 if(nq_spare_on)assert(first==next.bytes);
 assert(nq_spare_bytes==0);nq_release_bytes(&next);
 pthread_t threads[4];
 for(uintptr_t i=0;i<4;i++)assert(!pthread_create(&threads[i],NULL,exercise_spares,(void*)(i+1)));
 for(int i=0;i<4;i++)assert(!pthread_join(threads[i],NULL));
 size_t total=0;for(int i=0;i<NQ_REUSE_SLOTS;i++)total+=nq_spare[i].capacity;
 assert(total==nq_spare_bytes && total<=NQ_REUSE_MAX && (total>0)==nq_spare_on);
 // Force both cache limits and exhaust the cached blocks. No in-flight job may
 // claim an allocation that's still owned by another job.
 if(nq_spare_on) {
    while(nq_spare_bytes) free(nq_take(NQ_REUSE_MIN).bytes);
    nq_node full={0}, extra={0};
    nq_grow(&full,NQ_REUSE_MAX);nq_grow(&extra,NQ_REUSE_MIN);
    nq_release_bytes(&full);nq_release_bytes(&extra);
    assert(nq_spare_bytes==NQ_REUSE_MAX);
    nq_storage top=nq_take(NQ_REUSE_MAX);
    assert(top.bytes==full.bytes && !nq_take(NQ_REUSE_MIN).bytes);
    free(top.bytes);
    nq_node nodes[NQ_REUSE_SLOTS+1]={0};
    for(unsigned i=0;i<=NQ_REUSE_SLOTS;i++)nq_grow(&nodes[i],NQ_REUSE_MIN);
    for(unsigned i=0;i<=NQ_REUSE_SLOTS;i++)nq_release_bytes(&nodes[i]);
    assert(nq_spare_bytes==NQ_REUSE_SLOTS*NQ_REUSE_MIN);
    while(nq_spare_bytes) free(nq_take(NQ_REUSE_MIN).bytes);
 }
}
static void check_layout(void) {
 // Exercise the exact vector lengths and their neighbors with an unaligned
 // start and an allocation ending immediately after the final byte.
 for (size_t len=72;len<=152;len+=8) {
  uint8_t *left=malloc(len+8), *right=malloc(len+8);
  assert(left && right);
  for (size_t i=8;i<len+8;i++) left[i]=right[i]=(uint8_t)i;
  assert(nq_layout_equal(left+8,right+8,len));
  for (size_t i=8;i<len+8;i++) {
   right[i]^=0x80;
   assert(!nq_layout_equal(left+8,right+8,len));
   right[i]^=0x80;
  }
  free(left);free(right);
 }
 // Identical writes across pieces and links disappear. Equal sizes with
 // different data, partial stream updates and the bind after a cut survive.
 commands base={0}, changed={0}, tail={0}, draw={0};
 p_bind_vattr a={.n=2,.st={7,9}};
 p_bind_vstream b={.n=2}; b.st[1].stride=32;
 emit(&base,OP_BIND_VATTR,&a,16); emit(&base,OP_BIND_VSTREAM,&b,24);
 a.st[1]=11; emit(&changed,OP_BIND_VATTR,&a,16);
 b.n=1; emit(&changed,OP_BIND_VSTREAM,&b,16);
 uint64_t args[6]={0}; emit(&draw,OP_DRAW_IDX,args,sizeof args);
 static uint32_t word;
 event(&tail,OP_WAIT_EVENT,&word,3);
 uint64_t next[]={ctl_e(CTL_CHUNK,base.bytes,base.n),ctl_e(CTL_CHUNK,draw.bytes,draw.n),
     ctl_e(CTL_CHUNK,changed.bytes,changed.n),ctl_e(CTL_CHUNK,base.bytes,base.n),
     ctl_e(CTL_CHUNK,tail.bytes,tail.n),ctl_e(CTL_CHUNK,base.bytes,base.n)|CTL_LAST};
 uint64_t first[]={ctl_e(CTL_CHUNK,base.bytes,base.n),ctl_e(CTL_CHUNK,draw.bytes,draw.n),ctl_e(CTL_LINK,next,0)};
 int old=nq_layout; nq_layout=1;
 nq_job j={0}; nq_flatten(&j,(const void *)first); nq_end(&j);
 nq_layout=old;
 nq_node *n=j.first;
 size_t off=0;
 commands *want[]={&base,&draw,&draw,&changed,&base};
 for(unsigned i=0;i<5;i++){
   assert(off+want[i]->n<=n->length && !memcmp(n->bytes+off,want[i]->bytes,want[i]->n));
   off+=want[i]->n;
 }
 assert(n->length==off+8 && n->next->kind==NQ_EVENT && n->next->next==j.last);
 assert(j.last->length==base.n+8 && !memcmp(j.last->bytes,base.bytes,base.n));
 while(n){nq_node *after=n->next;free(n->bytes);free(n);n=after;}
 // A matching first record must not hide a changed companion. Stop at
 // the piece boundary even if a matching record follows it in memory.
 commands pair={0};
 a.st[1]=9; b.n=2; b.st[1].stride=64;
 emit(&pair,OP_BIND_VATTR,&a,16); emit(&pair,OP_BIND_VSTREAM,&b,24);
 for (int mode=1;mode<=2;mode++) {
   uint64_t pairs[]={ctl_e(CTL_CHUNK,base.bytes,base.n),
       ctl_e(CTL_CHUNK,base.bytes,base.n),ctl_e(CTL_CHUNK,base.bytes,24),
       ctl_e(CTL_CHUNK,pair.bytes,pair.n),ctl_e(CTL_CHUNK,pair.bytes,pair.n)|CTL_LAST};
   nq_job both={0};
   nq_layout=mode; nq_flatten(&both,(const void *)pairs); nq_end(&both); nq_layout=old;
   nq_node *node=both.first;
   assert(node==both.last && node->length==base.n+pair.n-24+8);
   assert(!memcmp(node->bytes,base.bytes,base.n));
   assert(!memcmp(node->bytes+base.n,pair.bytes+24,pair.n-24));
   free(node->bytes);free(node);
 }
 // Full-size layout pairs can be followed by a compact vertex buffer
 // and either form of indexed draw. Preserve every payload byte and
 // fall back for a changed stream or a new piece before the draw.
 commands layouts={0}, binds={0}, draws={0};
 uint8_t raw[136]={0};
 emit(&layouts,OP_BIND_VATTR,raw,72);
 emit(&layouts,OP_BIND_VSTREAM,raw,136);
 raw[4]=13;
 emit(&binds,OP_BIND_VBUF1,raw,16);
 for (int indirect=0;indirect<=1;indirect++) {
   draws.n=0;
   raw[31]=17; raw[63]=42;
   emit(&draws,OP_DRAW_IDX,raw,indirect?64:32);
   commands series={0};
   memcpy(cmd_bytes(&series),layouts.bytes,layouts.n);
   memcpy(series.bytes+layouts.n,binds.bytes,binds.n);
   memcpy(series.bytes+layouts.n+binds.n,draws.bytes,draws.n);
   size_t cut=layouts.n+binds.n;
   for(int split=0;split<=1;split++) for(int changed=0;changed<=1;changed++) {
     series.bytes[layouts.n-1]=changed;
     uint64_t stream[]={ctl_e(CTL_CHUNK,layouts.bytes,layouts.n),
         ctl_e(CTL_CHUNK,series.bytes,split?cut:cut+draws.n),
         ctl_e(CTL_CHUNK,draws.bytes,split?draws.n:0)|CTL_LAST};
     nq_job test={0};nq_layout=2;nq_flatten(&test,(const void *)stream);nq_end(&test);nq_layout=old;
     nq_node *node=test.first;
     size_t kept=changed?144:0;
     assert(node==test.last && node->length==cut+draws.n+kept+8);
     assert(!memcmp(node->bytes,layouts.bytes,layouts.n));
     assert(!memcmp(node->bytes+layouts.n,series.bytes+layouts.n-kept,kept+binds.n+draws.n));
     free(node->bytes);free(node);
   }
 }
 // First 64 writes differ. During the pause the game changes the binding
 // back. The first write on resumption must survive, the next may disappear.
 uint64_t pieces[321];
 for(unsigned i=0;i<321;i++){
   commands *v=(i<64 ? i%2 : i>=319) ? &changed : &base;
   pieces[i]=ctl_e(CTL_CHUNK,v->bytes,24);
 }
 pieces[320]|=CTL_LAST;
 nq_job later={0};
 nq_layout=1; nq_flatten(&later,(const void *)pieces); nq_end(&later); nq_layout=old;
 assert(later.first==later.last && later.first->length==320*24+8);
 for(unsigned i=0;i<320;i++)assert(!memcmp(later.first->bytes+i*24,ctl_addr(pieces[i]),24));
 free(later.first->bytes);free(later.first);
 // The continuous mode remembers all the changing writes, including the
 // first one in the pause above. Only the adjacent identical ones disappear.
 nq_job full={0};
 nq_layout=2; nq_flatten(&full,(const void *)pieces); nq_end(&full); nq_layout=old;
 assert(full.first==full.last && full.first->length==66*24+8);
 for(unsigned i=0;i<65;i++)assert(!memcmp(full.first->bytes+i*24,ctl_addr(pieces[i]),24));
 assert(!memcmp(full.first->bytes+65*24,changed.bytes,24));
 free(full.first->bytes);free(full.first);
}

static int check_stream(void) {
    int stream = atoi(getenv("TEST_STREAM"));
    enabled=1; frame_now=3;
    queue_t a={.serial=1};
    uint32_t word=0;
    commands one={0},two={0},three={0};
    mark(&one,11); mark(&two,22);mark(&three,33);
    event(&two,OP_SIGNAL_EVENT,&word,7);
    // Three 128 KiB pieces cross the thresholds in both modes. The
    // remaining commands must stay in the same submission as the markers.
    uint8_t *large = cmd_arena() + CMD_RECORDS;
    memcpy(large, one.bytes, one.n);
    ((op_hdr *)large)->size = 128u << 10;
    uint64_t piece = ctl_e(CTL_CHUNK, large, 128u << 10);
    for (int j = 0; j < 16; j++) {
        int hold = (j / 2) % 2;
        if (hold) nvn_queue_test_hold(1);
        uint64_t entries[] = {piece, piece, piece, ctl_e(CTL_CHUNK, two.bytes, two.n),
                              ctl_e(CTL_CHUNK, three.bytes, three.n) | CTL_LAST};
        uint64_t handle=(uintptr_t)entries;
        int before=nids;
        sync_t done={0};
        nvn_queue_submit(&a,1,&handle);
        nvn_queue_fence(&a,&done);
        if(hold) { assert(!nvn_sync_wait(&done,0));nvn_queue_test_hold(0); }
        finish(&done);retired();
        assert(nmarkers == 5*(j+1));
        for (int i = 3; i <= 5; i++) assert(markers[nmarkers-i] == 11);
        assert(markers[nmarkers-2] == 22 && markers[nmarkers-1] == 33);
        assert(nids-before==1+stream);
        assert(atomic_load(&last_fence)==j+1 && word==7);word=0;
        assert(replay_ids[nids-1]==replay_ids[before]);
    }
    if (stream) {
        // Stop the producer after the first piece. The worker can consume it,
        // but cannot submit, retire the job or publish its fence yet.
        nq_job *job = calloc(1, sizeof *job);
        assert(job);
        job->receipt = nq_new();
        job->objects.klen = 16;
        job->frame = 3;
        nq_id_assign(job);
        uint64_t prefix = ctl_e(CTL_CHUNK, one.bytes, one.n) | CTL_LAST;
        nq_flatten(job, (const uint8_t *)&prefix);
        nq_stream_state state = {.queue = &a};
        nq_job *tail = nq_stream_start(&state, job);
        assert(tail == &state.suffix);
        sync_t done = {0};
        nvn_queue_fence(&a, &done);
        uint64_t start = now_ns();
        for (;;) {
            pthread_mutex_lock(&mock_mu);
            int seen = nmarkers == 81;
            pthread_mutex_unlock(&mock_mu);
            if (seen) break;
            assert(now_ns() - start < 2000000000ull);
            usleep(100);
        }
        assert(!nvn_sync_wait(&done, 0) && atomic_load(&last_fence) == 16);
        int next = 81;
        if (stream == 2) {
            commands signal = {0};
            event(&signal, OP_SIGNAL_EVENT, &word, 9);
            uint64_t mid[] = {piece, ctl_e(CTL_CHUNK, signal.bytes, signal.n), piece | CTL_LAST};
            nq_flatten(tail, (const uint8_t *)mid);
            nq_stream_middle(&state);
            assert(state.prefix->signal_count == 1);
            assert(state.prefix->signals[0].event == &word && state.prefix->signals[0].value == 9);
            next += 2;
            for (;;) {
                pthread_mutex_lock(&mock_mu);
                int seen = nmarkers == next;
                pthread_mutex_unlock(&mock_mu);
                if (seen) break;
                assert(now_ns() - start < 2000000000ull);
                usleep(100);
            }
            assert(!nvn_sync_wait(&done, 0) && atomic_load(&last_fence) == 16);
            assert(word == 0);
        }
        // Keep the real event cut in the suffix. The last marker must wait.
        volatile uint32_t gate = 0;
        commands rest = {0};
        mark(&rest, 44);
        event(&rest, OP_WAIT_EVENT, &gate, 1);
        mark(&rest, 55);
        uint64_t handle = ctl_e(CTL_CHUNK, rest.bytes, rest.n) | CTL_LAST;
        nq_flatten(tail, (const uint8_t *)&handle);
        nq_end(tail);
        nq_stream_finish(&state);
        while (atomic_load(&completed) < 17) {
            assert(now_ns() - start < 2000000000ull);
            usleep(100);
        }
        assert(!nvn_sync_wait(&done, 0));
        pthread_mutex_lock(&mock_mu);
        assert(nmarkers == next + 1 && markers[next] == 44);
        pthread_mutex_unlock(&mock_mu);
        nvn_event_publish(&gate, 0, 1);
        finish(&done);
        retired();
        assert(nmarkers == next + 2 && markers[next + 1] == 55 && atomic_load(&last_fence) == 18);
        if (stream == 2) assert(word == 9);
        assert(!nq_building);
    }
    nvn_queue_forget(&a);
    assert(!registry_pins&&!prog_pins&&!tex_pins);
    return 0;
}

int main(void) {
 if (getenv("TEST_STREAM")) return check_stream();
 check_copies();check_layout();check_lookahead();check_storage();
 atomic_store(&frame_now,3);
 // Disabled hooks preserve physical ticket representation and release-ordered stores.
 uint32_t word=0;nvn_event_publish(&word,0,4);nvn_event_publish_gpu(&word,1,2,99);assert(word==6);
 sync_t physical={.fenced=2,.fence=45};nvn_sync_release(&physical);assert(physical.fenced==2&&physical.fence==45);
 nvn_queue_present_release(123);nvn_queue_gpu_progress();
 enabled=1;
 queue_t a={.serial=1},b={.serial=2},c={.serial=3},d={.serial=4};
 // A consumer submitted first parks; unrelated ready work and its later producer
 // progress. Original descriptors and nested CALL records are immutable copies.
 nvn_queue_test_hold(1);word=0;commands first={0},nested={0},producer={0};
 prog_t prog={.serial=81,.nstage=1};tex_t tex={.serial=91};
 p_bind_program bp={.prog=&prog};p_set_rt rt={.n=1};rt.color[0]=&tex;
 emit(&nested,OP_BIND_PROGRAM,&bp,sizeof bp);emit(&nested,OP_SET_RT,&rt,sizeof rt);mark(&nested,10);
 event(&first,OP_WAIT_EVENT,&word,1);memcpy(first.bytes+first.n,nested.bytes,nested.n);first.n+=nested.n;   // a call is copied in when it is recorded (f02d0474c), so the nested records are the recording's own
 sync_t sa={0},sb={0};submit(&a,&first,&sa);prog.serial=82;tex.serial=92;memset(nested.bytes,0xcc,CMD_BYTES);memset(first.bytes,0xcc,CMD_BYTES);   // (the submitted recording itself: the queue must have copied it)
 mark(&producer,20);event(&producer,OP_SIGNAL_EVENT,&word,1);submit(&b,&producer,&sb);
 nvn_queue_test_hold(0);finish(&sa);finish(&sb);retired();
 assert(nmarkers==2&&markers[0]==20&&markers[1]==10);assert(seen_prog==81&&seen_tex==91);
 assert(nids==2&&replay_ids[0]>replay_ids[1]);assert(!tex_pins&&!prog_pins);
 // A queued exact event write may satisfy a wait without a CPU completion stall.
 // A wait-only tail still owns its producer fence and cannot signal prematurely.
 auto_complete=0;word=0;commands p={0};event(&p,OP_SIGNAL_EVENT,&word,7);sync_t sp={0};submit(&c,&p,&sp);wait_published(&sp);
 commands onlywait={0};event(&onlywait,OP_WAIT_EVENT,&word,7);sync_t sw={0};submit(&d,&onlywait,&sw);wait_published(&sw);
 assert(!nvn_sync_wait(&sw,0));
 pthread_mutex_lock(&nq_mu);assert(((nq_receipt*)(uintptr_t)sw.fence)->fence==((nq_receipt*)(uintptr_t)sp.fence)->fence);pthread_mutex_unlock(&nq_mu);
 atomic_store(&completed,atomic_load(&last_fence));nvn_event_publish_gpu(&word,0,7,atomic_load(&completed));nvn_queue_gpu_progress();finish(&sp);finish(&sw);retired();auto_complete=1;
 // Queue wait snapshots a receipt: re-fencing/finalizing that sync cannot release
 // a continuation still depending on the originally parked queue.
 word=0;commands parked={0};event(&parked,OP_WAIT_EVENT,&word,8);mark(&parked,30);sync_t old={0},waiter={0};submit(&a,&parked,&old);
 nvn_queue_wait_sync(&b,&old);commands after={0};mark(&after,40);submit(&b,&after,&waiter);
 nvn_queue_fence(&c,&old);nvn_sync_release(&old);assert(!nvn_sync_wait(&waiter,0));
 nvn_event_publish(&word,0,8);finish(&waiter);retired();assert(markers[2]==30&&markers[3]==40);
 // Present owns its copied texture until replay, then its receipt until acquire.
 nvn_queue_test_hold(1);tex.serial=101;uint64_t ticket=nvn_queue_present(&a,&tex,0,NULL);tex.serial=102;
 nvn_queue_test_hold(0);nvn_queue_present_wait(ticket);nvn_queue_present_release(ticket);retired();assert(present_tex==101&&!tex_pins);
 // Host/codec completion replaces a logical receipt with an immediate fence,
 // releasing only its own reference; already captured wait receipts stay valid.
 sync_t cpu={.magic=MAGIC('S','Y','N','C')};nvn_queue_fence(&a,&cpu);
 pthread_mutex_lock(&nq_mu);nq_receipt *old_cpu=(void*)(uintptr_t)cpu.fence;unsigned refs=old_cpu->refs;pthread_mutex_unlock(&nq_mu);
 assert(nvn_host_signal_sync(&cpu)==0 && cpu.fenced==1 && !cpu.fence);
 pthread_mutex_lock(&nq_mu);assert(old_cpu->refs==refs-1);pthread_mutex_unlock(&nq_mu);
 // Finalize retires each queue and its receipt without leaking parked ownership.
 nvn_queue_forget(&a);nvn_queue_forget(&b);nvn_queue_forget(&c);nvn_queue_forget(&d);
 assert(!registry_pins&&!prog_pins&&!tex_pins);
 puts("logical queues: ordering, receipt fences, snapshots and out-of-order retirement passed");
 return 0;
}
"""

class LogicalQueues(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "host C compiler required")
    @unittest.skipUnless(host_cc.sanitizers(), 'a host C compiler with ASan and UBSan is required (MinGW has neither)')
    def test_actual_scheduler(self):
        out = ROOT / "target/tests"
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out, prefix="logical-queues-") as temp:
            c, exe = Path(temp)/"test.c", Path(temp)/"test"
            source=(ROOT/"nxnative/dm/gfx/nvn/hle_nvn.c").read_text(encoding='utf-8')
            start=source.index("int nvn_host_signal_sync(")
            end=source.index("\n}",start)+2
            c.write_text(C.replace("HOST_SIGNAL",source[start:end]), encoding='utf-8')
            subprocess.run(["cc", "-std=gnu11", "-O1", "-g", "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer", "-pthread",
                "-I"+str(ROOT/"nxnative/dm/gfx/nvn"),
                "-I"+str(ROOT/"nxnative/dm/gfx/nvn/include"),
                "-I"+str(ROOT/"nxnative/dm/android/compat/include"),
                str(c), str(ROOT/"nxnative/dm/gfx/nvn/nvn_capture.c"), "-o", str(exe)], check=True)
            for stream, fast, capture, expected in ((0, 2, False, 0), (1, 2, False, 1),
                                                     (2, 2, False, 2), (2, 1, False, 0),
                                                     (2, 2, True, 0), (3, 2, False, 0),
                                                     (1, 1, False, 0), (1, 2, True, 0)):
                env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0", DM_NVN_ENQ_FAST=str(fast),
                           DM_NVN_NQ_STREAM=str(stream), TEST_STREAM=str(expected))
                env.pop("DM_NVN_CAPTURE", None)
                if capture:
                    env["DM_NVN_CAPTURE"] = "1:1:unused"
                subprocess.run([str(exe)], check=True, timeout=15, env=env)
            for reuse, span, ahead, expected in (
                (0, 0, None, 4), (0, 1, 0, 0), (1, 0, 1, 1), (0, 1, 4, 4),
                (1, 1, 16, 16), (0, 1, 64, 64), (0, 1, 65, 64), (0, 1, -1, 0),
            ):
                env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0",
                           DM_NVN_NQ_REUSE=str(reuse), DM_NVN_NQ_SPAN=str(span),
                           TEST_EXPECT_PREFETCH=str(expected))
                if ahead is None:
                    env.pop("DM_NVN_NQ_PREFETCH", None)
                else:
                    env["DM_NVN_NQ_PREFETCH"] = str(ahead)
                subprocess.run([str(exe)], check=True, timeout=15, env=env)


    @unittest.skipUnless(shutil.which("cc"), "host C compiler required")
    @unittest.skipUnless(host_cc.posix() and host_cc.sanitizers(), 'a POSIX host C compiler with ASan and UBSan is required (MinGW has no setenv, libasan or libubsan)')
    def test_live_trace_budget(self):
        src=(ROOT/"nxnative/dm/gfx/nvn/nvn_queue.inc").read_text(encoding='utf-8')
        start=src.index("static void nq_trace(")
        trace=src[start:src.index("\n}\n",start)+2]
        code=r"""
#define _GNU_SOURCE
#define __ANDROID__ 1
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
typedef struct { uint64_t serial; } nq_queue;
typedef struct { uint64_t id,frame; } nq_job;
typedef struct { unsigned kind,mode; volatile uint32_t *event; uint32_t value; } nq_node;
static int lines;
static char last[512];
static void log_line(const char *fmt,...) {
 va_list ap;va_start(ap,fmt);vsnprintf(last,sizeof last,fmt,ap);va_end(ap);lines++;
}
#define LOG log_line
TRACE
int main(void) {
 nq_queue q={7};nq_job j={19,23};volatile uint32_t word=9;nq_node n={1,0,&word,9};
 unsetenv("DM_NVN_QUEUE_DIAG");
 nq_trace("park",&q,&j,&n,29);assert(!lines);
 setenv("DM_NVN_QUEUE_DIAG","2",1);
 for(int i=0;i<5;i++) nq_trace("resume",&q,&j,&n,29);
 assert(lines==2&&strstr(last,"queue=7 job=19 frame=23")&&strstr(last,"current=9 fence=29"));
 // Exhausted budgets do not automatically renew; explicitly disarm/rearm does.
 setenv("DM_NVN_QUEUE_DIAG","0",1);nq_trace("off",&q,&j,&n,0);assert(lines==2);
 setenv("DM_NVN_QUEUE_DIAG","2",1);nq_trace("new",&q,&j,&n,30);assert(lines==3);
 setenv("DM_NVN_QUEUE_DIAG","-1",1);nq_trace("off",&q,&j,&n,0);assert(lines==3);
 setenv("DM_NVN_QUEUE_DIAG","1000",1);
 n.event=NULL;for(int i=0;i<70;i++)nq_trace("cap",&q,&j,&n,31);
 assert(lines==67&&strstr(last,"current=0 fence=31"));
 return 0;
}
""".replace("TRACE",trace)
        out=ROOT/"target/tests";out.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out,prefix="queue-diag-") as temp:
            c,exe=Path(temp)/"test.c",Path(temp)/"test";c.write_text(code, encoding='utf-8')
            subprocess.run(["cc","-std=gnu11","-O1","-g","-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",str(c),"-o",str(exe)],check=True)
            subprocess.run([str(exe)],check=True,timeout=5)

    @unittest.skipUnless(shutil.which("cc"), "host C compiler required")
    @unittest.skipUnless(host_cc.posix() and host_cc.sanitizers(), 'a POSIX host C compiler with ASan and UBSan is required (MinGW has no setenv, libasan or libubsan)')
    def test_startup_gate_and_program_snapshot(self):
        hle = (ROOT/"nxnative/dm/gfx/nvn/hle_nvn.c").read_text(encoding='utf-8')
        common = (ROOT/"nxnative/dm/android/gfx_common.c").read_text(encoding='utf-8')
        gate = hle[hle.index("static pthread_once_t g_nq_config_once"):hle.index("\n#else\nint nvn_logical_queues_on")]
        start = common.index("void mtl_prog_snapshot(")
        end = common.index("\nvoid mtl_prog_unpin", start)
        snapshot = common[start:end]
        code = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "nvn_obj.h"
#define NVN_LOGICAL_QUEUES 1
#define LOG(...) ((void)0)
GATE
static uint64_t next_serial=99, saved_serial, saved_word;
static int reads;
uint64_t nvn_new_serial(void) { return ++next_serial; }
int prog_key(const prog_t *p,unsigned stage,uint8_t key[8]) {
 assert(stage<p->nstage); if(saved_serial!=p->serial) {
  saved_serial=p->serial;saved_word=*(const uint64_t*)p->sd[stage].control;reads++;
 }
 memcpy(key,&saved_word,8);return 1;
}
SNAPSHOT
static void *thread(void *p) { for(int i=0;i<1000;i++) assert(nvn_logical_queues_on()==(int)(uintptr_t)p);return NULL; }
int main(int argc,char **argv) {
 assert(argc==2);int expected=atoi(argv[1]);assert(nvn_logical_queues_on()==expected);
 setenv("DM_NVN_LOGICAL_QUEUES",expected?"0":"1",1);
 pthread_t t[4];for(int i=0;i<4;i++)assert(!pthread_create(&t[i],NULL,thread,(void*)(uintptr_t)expected));
 for(int i=0;i<4;i++)pthread_join(t[i],NULL);
 uint64_t control=0x12345678;prog_t p={.serial=77,.nstage=1},copy;p.sd[0].control=&control;
 mtl_prog_snapshot(&copy,&p);assert(reads==1&&copy.serial==77&&copy.nstage==1);
 p.serial=78;p.nstage=0;control=0;uint8_t key[8];assert(prog_key(&copy,0,key));uint64_t word;memcpy(&word,key,8);assert(word==0x12345678&&reads==1);
 // Serial-less descriptors acquire their own process-lived key identity.
 p=(prog_t){.nstage=1};control=0xabcdef;p.sd[0].control=&control;mtl_prog_snapshot(&copy,&p);
 assert(!p.serial&&copy.serial==100&&reads==2);control=0;prog_key(&copy,0,key);memcpy(&word,key,8);assert(word==0xabcdef);
 return 0;
}
""".replace("GATE",gate).replace("SNAPSHOT",snapshot)
        out=ROOT/"target/tests"
        out.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out,prefix="logical-gate-") as temp:
            c,exe=Path(temp)/"test.c",Path(temp)/"test"
            c.write_text(code, encoding='utf-8')
            subprocess.run(["cc","-std=gnu11","-O1","-g","-fsanitize=address,undefined",
                "-fno-omit-frame-pointer","-pthread","-I"+str(ROOT/"nxnative/dm/gfx/nvn"),
                "-I"+str(ROOT/"nxnative/dm/gfx/nvn/include"),str(c),"-o",str(exe)],check=True)
            for value,expected in [("",0),("0",0),("1",1),("01",0),("2",0),("yes",0)]:
                subprocess.run([str(exe),str(expected)],check=True,timeout=5,
                               env=dict(os.environ,DM_NVN_LOGICAL_QUEUES=value))

if __name__ == "__main__":
    unittest.main()

