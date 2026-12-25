// Native recording ownership tests: no device, NVN runtime, or Vulkan dependency.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <pthread.h>
#include <string.h>
#include "../../gfx/nvn/nvn_obj.h"
#include "../../gfx/nvn/nvn_cmd_artifact.h"
#define LOG(...) do { if (0) fprintf(stderr, __VA_ARGS__); } while (0)
static void die(const char *fmt, ...) { va_list ap; va_start(ap,fmt); vfprintf(stderr,fmt,ap); va_end(ap); abort(); }
static int nvn_logical_queues_on(void) { return 0; }
static int ctl_handle_ok(uint64_t h) { return h && !(h & 7); }
typedef struct { const uint8_t *e; int done; } ctl_iter;
static int ctl_next(ctl_iter *it, uint64_t *v) {
    if (it->done) return 0;
    memcpy(v,it->e,8); it->e += 8; it->done = !!(*v & CTL_LAST); *v &= ~CTL_LAST;
    assert(ctl_is_chunk(ctl_kind(*v))); return 1;
}
static void artifact_pending(cmd_t *);
static uint8_t *cmd_alloc(cmd_t *o, uint32_t n) { artifact_pending(o); uint8_t *p = o->cur; o->cur += n; assert(o->cur <= o->end); return p; }
static void cs_op(uint32_t op, uint32_t n) { (void)op; (void)n; }
#define __ANDROID__ 1
#include "../../gfx/nvn/nvn_cmd_frontend.inc"
#undef __ANDROID__

static nvn_cmd_artifact *span(const void *p, size_t n) { return nvn_cmd_span_create(p,n,artifact_summarize,artifact_relocations); }
static unsigned visits, enters, leaves, skips;
static uint64_t skip_serial;
static int enter(void *p,const nvn_cmd_artifact *a) { (void)p; enters++; return nvn_cmd_serial(a) == skip_serial; }
static int visit(void *ctx,const nvn_cmd_artifact *a,const uint8_t *p,size_t n) { (void)ctx;(void)a;(void)p;(void)n; visits++; return 0; }
static int leave(void *ctx,const nvn_cmd_artifact *a,int skipped) { (void)ctx;(void)a; leaves++; skips += skipped; return 0; }
static void test_snapshot_graph(void) {
    struct { op_hdr h; p_bind_buf b; } rec = {{OP_BIND_UBO,32},{0,3,0x1234,16}};
    nvn_cmd_artifact *leaf = span(&rec,sizeof rec); assert(leaf);
    const nvn_cmd_artifact *children[] = {leaf,leaf};
    nvn_cmd_artifact *list = nvn_cmd_list_create(children,2), *same = nvn_cmd_snapshot(list);
    assert(same == list); nvn_cmd_unref(same);
    rec.b.addr = 0x5678;
    nvn_cmd_artifact *patched = nvn_cmd_snapshot(list); assert(patched && patched != list);
    assert(nvn_cmd_child(patched,0) == nvn_cmd_child(patched,1));
    assert(nvn_cmd_child(patched,0) != leaf);
    size_t n; const uint8_t *old = nvn_cmd_data(leaf,&n);
    assert(((const p_bind_buf *)(old+8))->addr == 0x1234);
    assert(((const p_bind_buf *)(nvn_cmd_data(nvn_cmd_child(patched,0),&n)+8))->addr == 0x5678);
    // Already acquired data remains immutable and executable after guest reuse.
    memset(&rec,0,sizeof rec);
    visits=enters=leaves=skips=0; skip_serial=nvn_cmd_serial(nvn_cmd_child(patched,0));
    nvn_cmd_visitor v={enter,visit,leave};
    assert(!nvn_cmd_walk(patched,&v,NULL)); assert(enters==3 && leaves==3 && skips==2 && visits==0);
    nvn_cmd_invalidate_source(patched,(uintptr_t)&rec,sizeof rec);
    assert(!nvn_cmd_snapshot(patched)); skip_serial=0;
    assert(!nvn_cmd_walk(patched,&v,NULL)); assert(visits==2);
    nvn_cmd_unref(leaf); nvn_cmd_unref(list); nvn_cmd_unref(patched);
}
static void test_typed_copy(void) {
    struct { op_hdr h; p_copy_b2t p; tex_t texture; } rec;
    memset(&rec,0,sizeof rec); rec.h=(op_hdr){OP_COPY_B2T,sizeof rec}; rec.p.tex=&rec.texture;
    // Numerically resembles an embedded pointer, but is an actual GPU address.
    rec.p.src=(uintptr_t)&rec.texture; rec.texture.serial=0xabc;
    nvn_cmd_artifact *a=span(&rec,sizeof rec); assert(a);
    size_t n; const uint8_t *data=nvn_cmd_data(a,&n); const p_copy_b2t *p=(const void *)(data+8);
    assert(p->src==(uintptr_t)&rec.texture); assert((uintptr_t)p->tex==(uintptr_t)data+offsetof(typeof(rec),texture));
    assert(p->tex->serial==0xabc);
    uint8_t dest[sizeof rec] __attribute__((aligned(8))); cmd_t command={0}; command.cur=dest; command.end=dest+sizeof dest;
    assert(!artifact_copy_span(&command,a,data,n));
    const p_copy_b2t *copy=(const void *)(dest+8);
    assert((uintptr_t)copy->tex==(uintptr_t)dest+offsetof(typeof(rec),texture));
    assert(copy->src==(uintptr_t)&rec.texture);
    nvn_cmd_artifact *copied=span(dest,sizeof dest); assert(copied);
    memset(&rec,0,sizeof rec); nvn_cmd_unref(a);
    nvn_cmd_artifact *same=nvn_cmd_snapshot(copied); assert(same==copied);
    p=(const void *)(nvn_cmd_data(copied,&n)+8); assert(p->tex->serial==0xabc);
    nvn_cmd_unref(same); nvn_cmd_unref(copied);
}
static void test_registry_reuse(void) {
    struct { op_hdr h; p_bind_buf b; } one={{OP_BIND_UBO,32},{0,0,1,16}}, two={{OP_BIND_UBO,32},{0,1,2,16}};
    uint64_t ctl=ctl_e(CTL_CHUNK,&one,sizeof one)|CTL_LAST, handle=(uintptr_t)&ctl;
    nvn_cmd_artifact *a=nvn_cmd_acquire(handle); assert(a);
    const nvn_cmd_artifact *edge[]={a}; nvn_cmd_artifact *caller=nvn_cmd_list_create(edge,1);
    artifact_control_write(handle); ctl=ctl_e(CTL_CHUNK,&two,sizeof two)|CTL_LAST;
    nvn_cmd_artifact *b=nvn_cmd_acquire(handle); assert(b && nvn_cmd_serial(b)!=nvn_cmd_serial(a));
    nvn_cmd_unref(a);
    nvn_cmd_artifact *held=nvn_cmd_snapshot(caller); assert(held==caller);
    size_t n; const p_bind_buf *old=(const void *)(nvn_cmd_data(nvn_cmd_child(nvn_cmd_child(caller,0),0),&n)+8);
    assert(old->index==0 && old->addr==1); // Call edge survives source control-memory reuse.
    artifact_forget_source((uintptr_t)&two,sizeof two);
    assert(!nvn_cmd_acquire(handle)); // Never reinterpret a known invalid source.
    nvn_cmd_unref(held); nvn_cmd_unref(caller); nvn_cmd_unref(b);
}
static void test_summary_and_invalid(void) {
    nvn_cmd_summary a={0}, b={0}; a.ubo_write[0]=1u<<3; b.ubo_read[0]=(1u<<3)|(1u<<5); b.ubo_write[1]=2;
    nvn_cmd_summary_then(&a,&b); assert(a.ubo_read[0]==(1u<<5) && a.ubo_write[1]==2);
    op_hdr bad={OP_DRAW,0}; assert(!span(&bad,sizeof bad)); bad.size=16; assert(!span(&bad,sizeof bad));
    bad.op=OP_COPY_T2T; bad.size=8; assert(!span(&bad,sizeof bad));
}

static int native_island(const nvn_cmd_artifact *a) {
    const nvn_cmd_summary *s=nvn_cmd_get_summary(a);
    return (s->flags & NVN_CMD_HAS_DRAW) &&
        !(s->flags & (NVN_CMD_UNKNOWN|NVN_CMD_DEFERRED|NVN_CMD_HAS_SIDE_EFFECT)) &&
        !(s->writes & (NVN_CMD_TARGETS|NVN_CMD_POOLS));
}
static void builder_clear(artifact_builder *b) {
    for(size_t i=0;i<b->n;i++) nvn_cmd_unref(b->children[i]);
    free(b->children); memset(b,0,sizeof *b);
}
typedef struct { uint32_t ops[256]; size_t n; } op_sequence;
static int sequence(void *ctx,const nvn_cmd_artifact *a,const uint8_t *p,size_t n) {
    (void)a; op_sequence *seq=ctx;
    for(size_t at=0;at<n;) { op_hdr h; memcpy(&h,p+at,8); assert(seq->n<256); seq->ops[seq->n++]=h.op; at+=h.size; }
    return 0;
}
static void test_semantic_spans(void) {
    struct {
        op_hdr begin;
        struct { op_hdr h; p_set_rt p; } target;
        struct { op_hdr h; p_bind_buf b; } bind;
        struct { op_hdr h; p_draw d; } draw1;
        struct { op_hdr h; uint64_t bits; } barrier;
        struct { op_hdr h; p_draw d; } draw2;
        struct { op_hdr h; p_set_pool p; } pool;
        struct { op_hdr h; p_draw_idx d; } draw3;
    } rec={0};
    rec.begin=(op_hdr){OP_BEGIN,8};
    rec.target.h=(op_hdr){OP_SET_RT,sizeof rec.target};
    rec.bind.h=(op_hdr){OP_BIND_UBO,sizeof rec.bind}; rec.bind.b=(p_bind_buf){0,3,0x1000,16};
    rec.draw1.h=(op_hdr){OP_DRAW,sizeof rec.draw1}; rec.draw1.d.count=3;
    rec.barrier.h=(op_hdr){OP_BARRIER,sizeof rec.barrier};
    rec.draw2.h=(op_hdr){OP_DRAW,sizeof rec.draw2}; rec.draw2.d.count=6;
    rec.pool.h=(op_hdr){OP_SET_TEX_POOL,sizeof rec.pool};
    rec.draw3.h=(op_hdr){OP_DRAW_IDX,sizeof rec.draw3}; rec.draw3.d.count=9;
    artifact_builder b={0}; artifact_add_spans(&b,(const void *)&rec,sizeof rec);
    assert(b.n==7); assert(!native_island(b.children[0]) && !native_island(b.children[1]));
    assert(native_island(b.children[2]) && !native_island(b.children[3]));
    assert(native_island(b.children[4]) && !native_island(b.children[5]) && native_island(b.children[6]));
    nvn_cmd_artifact *a=nvn_cmd_list_create((const nvn_cmd_artifact *const *)b.children,b.n);
    builder_clear(&b);
    nvn_cmd_visitor v={.span=sequence}; op_sequence seq={0}; assert(!nvn_cmd_walk(a,&v,&seq));
    uint32_t expected[]={OP_BEGIN,OP_SET_RT,OP_BIND_UBO,OP_DRAW,OP_BARRIER,OP_DRAW,OP_SET_TEX_POOL,OP_DRAW_IDX};
    assert(seq.n==sizeof expected/sizeof *expected && !memcmp(seq.ops,expected,sizeof expected));
    uint64_t child_handle=0, caller_handle=0;
    artifact_put((uintptr_t)&child_handle,a);
    cmd_t caller={0}; artifact_begin(&caller);
    artifact_piece(&caller,ctl_e(CTL_CHUNK,&rec.draw1,sizeof rec.draw1));
    artifact_call(&caller,(uintptr_t)&child_handle);
    artifact_piece(&caller,ctl_e(CTL_CHUNK,&rec.draw2,sizeof rec.draw2));
    artifact_end(&caller,(uintptr_t)&caller_handle);
    nvn_cmd_artifact *called=nvn_cmd_acquire((uintptr_t)&caller_handle); assert(called);
    memset(&seq,0,sizeof seq); assert(!nvn_cmd_walk(called,&v,&seq));
    assert(seq.n==10 && seq.ops[0]==OP_DRAW && seq.ops[9]==OP_DRAW);
    assert(!memcmp(seq.ops+1,expected,sizeof expected));
    uint8_t copied[sizeof rec] __attribute__((aligned(8)));
    cmd_t copy={.cur=copied,.end=copied+sizeof copied};
    artifact_copy(&copy,(uintptr_t)&child_handle); assert(copy.cur==copy.end);
    artifact_add_spans(&b,copied,sizeof copied); assert(b.n==7);
    nvn_cmd_artifact *copy_list=nvn_cmd_list_create((const nvn_cmd_artifact *const *)b.children,b.n);
    builder_clear(&b); memset(&seq,0,sizeof seq); assert(!nvn_cmd_walk(copy_list,&v,&seq));
    assert(seq.n==8 && !memcmp(seq.ops,expected,sizeof expected));
    nvn_cmd_unref(copy_list); nvn_cmd_unref(called);
    artifact_control_write((uintptr_t)&child_handle); artifact_control_write((uintptr_t)&caller_handle);
    rec.bind.b.addr=0x2000;
    nvn_cmd_artifact *patched=nvn_cmd_snapshot(a); assert(patched && patched!=a);
    for(size_t i=0;i<7;i++) assert((nvn_cmd_child(a,i)==nvn_cmd_child(patched,i)) == (i!=2));
    assert(native_island(nvn_cmd_child(patched,2)));
    size_t n; const uint8_t *old=nvn_cmd_data(nvn_cmd_child(a,2),&n);
    assert(((const p_bind_buf *)(old+8))->addr==0x1000);
    nvn_cmd_invalidate_source(patched,(uintptr_t)&rec.draw2,sizeof rec.draw2);
    assert(!nvn_cmd_snapshot(patched)); // Each split still validates the exact original byte range.
    memset(&seq,0,sizeof seq); assert(!nvn_cmd_walk(patched,&v,&seq)); assert(seq.n==8);
    nvn_cmd_unref(a); nvn_cmd_unref(patched);

    struct {op_hdr h;p_draw d;} many[65]={0};
    for(size_t i=0;i<65;i++) { many[i].h=(op_hdr){OP_DRAW,sizeof many[i]}; many[i].d.count=3; }
    artifact_add_spans(&b,(const void *)many,sizeof many); assert(b.n==2);
    assert(nvn_cmd_bytes(b.children[0])==64*sizeof many[0] && nvn_cmd_bytes(b.children[1])==sizeof many[0]);
    assert(native_island(b.children[0]) && native_island(b.children[1])); builder_clear(&b);
    many[1].d.ind=0x1000;
    artifact_add_spans(&b,(const void *)many,3*sizeof many[0]); assert(b.n==3);
    assert(native_island(b.children[0]) && !native_island(b.children[1]) && native_island(b.children[2]));
    builder_clear(&b);
}
static const nvn_cmd_artifact *only_child(const nvn_cmd_artifact *a) { assert(nvn_cmd_child_count(a)==1); return nvn_cmd_child(a,0); }
static nvn_cmd_artifact *new_caller(uint64_t caller_handle,uint64_t child_handle) {
    cmd_t c={0}; artifact_begin(&c); artifact_call(&c,child_handle); artifact_end(&c,caller_handle);
    return nvn_cmd_acquire(caller_handle);
}
static void test_changed_child_reuse(void) {
    struct {op_hdr h;p_bind_buf b;} rec={{OP_BIND_UBO,32},{0,0,0x1111,16}};
    uint64_t control=ctl_e(CTL_CHUNK,&rec,sizeof rec)|CTL_LAST, parent[3]={0};
    artifact_control_write((uintptr_t)&control);
    nvn_cmd_artifact *source=nvn_cmd_acquire((uintptr_t)&control); assert(source);
    rec.b.addr=0x2222;
    nvn_cmd_artifact *first=new_caller((uintptr_t)&parent[0],(uintptr_t)&control);
    nvn_cmd_artifact *second=new_caller((uintptr_t)&parent[1],(uintptr_t)&control);
    assert(first && second && only_child(first)==only_child(second)); // New callers reuse the patched child's identity.
    rec.b.addr=0x3333;
    nvn_cmd_artifact *third=new_caller((uintptr_t)&parent[2],(uintptr_t)&control); assert(third);
    assert(only_child(first)!=only_child(third));
    size_t n;
    const p_bind_buf *old=(const void *)(nvn_cmd_data(only_child(only_child(first)),&n)+8);
    const p_bind_buf *now=(const void *)(nvn_cmd_data(only_child(only_child(third)),&n)+8);
    assert(old->addr==0x2222 && now->addr==0x3333);
    // Cached versions must be invalidated even after their registry roots disappear.
    for(size_t i=0;i<3;i++) artifact_control_write((uintptr_t)&parent[i]);
    artifact_forget_source((uintptr_t)&rec,sizeof rec);
    assert(!nvn_cmd_acquire((uintptr_t)&control));
    op_sequence seq={0}; nvn_cmd_visitor v={.span=sequence}; assert(!nvn_cmd_walk(first,&v,&seq) && seq.n==1);
    nvn_cmd_unref(source); nvn_cmd_unref(first); nvn_cmd_unref(second); nvn_cmd_unref(third);
}
static void test_revision_bound(void) {
    uint64_t baseline; nvn_cmd_memory_stats(&baseline,NULL);
    struct {op_hdr h;p_bind_buf b;} rec={{OP_BIND_UBO,32},{0,0,1,16}};
    nvn_cmd_artifact *leaf=span(&rec,sizeof rec); assert(leaf);
    const nvn_cmd_artifact *children[]={leaf,leaf};
    nvn_cmd_artifact *a=nvn_cmd_list_create(children,2); nvn_cmd_unref(leaf); assert(a);
    // A tiny bound forces recursive replacement/eviction while the active snapshot owns its candidate.
    nvn_cmd_revisions *r=nvn_cmd_revisions_create(1,2*sizeof rec); assert(r);
    for(unsigned i=2;i<100;i++) {
        rec.b.addr=i; nvn_cmd_artifact *s=nvn_cmd_snapshot_cached(a,r); assert(s);
        assert(nvn_cmd_child(s,0)==nvn_cmd_child(s,1));
        size_t n; assert(((const p_bind_buf *)(nvn_cmd_data(nvn_cmd_child(s,0),&n)+8))->addr==i);
        nvn_cmd_artifact *same=nvn_cmd_snapshot_cached(a,r); assert(same==s);
        nvn_cmd_unref(same); nvn_cmd_unref(s);
    }
    uint64_t objects; nvn_cmd_memory_stats(&objects,NULL); assert(objects-baseline==4); // Two original + two latest nodes, no version chain.
    nvn_cmd_revisions_destroy(r); nvn_cmd_unref(a);
}
static void test_revision_freed_source(void) {
    struct record {op_hdr h;p_bind_buf b;} *rec=calloc(1,sizeof *rec); assert(rec);
    rec->h=(op_hdr){OP_BIND_UBO,sizeof *rec}; rec->b.addr=1;
    nvn_cmd_artifact *a=span(rec,sizeof *rec); assert(a);
    nvn_cmd_revisions *r=nvn_cmd_revisions_create(4,1024); assert(r);
    rec->b.addr=2; nvn_cmd_artifact *patched=nvn_cmd_snapshot_cached(a,r); assert(patched && patched!=a);
    nvn_cmd_invalidate_source(a,(uintptr_t)rec,sizeof *rec);
    nvn_cmd_revisions_invalidate_source(r,(uintptr_t)rec,sizeof *rec);
    free(rec);
    assert(!nvn_cmd_snapshot_cached(a,r)); // ASan would catch a stale source comparison.
    size_t n; assert(((const p_bind_buf *)(nvn_cmd_data(patched,&n)+8))->addr==2);
    nvn_cmd_unref(patched); nvn_cmd_unref(a); nvn_cmd_revisions_destroy(r);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "capture")) {
        setenv("DM_NVN_NATIVE_ARTIFACTS","1",1); setenv("DM_NVN_CAPTURE","1:1:capture.bin",1);
        assert(!nvn_cmd_artifacts_enabled()); puts("command artifacts: capture retains canonical mode"); return 0;
    }
    unsetenv("DM_NVN_CAPTURE");
    setenv("DM_NVN_NATIVE_ARTIFACTS","1",1);
    test_snapshot_graph(); test_typed_copy(); test_registry_reuse(); test_summary_and_invalid();
    test_semantic_spans(); test_changed_child_reuse(); test_revision_bound(); test_revision_freed_source();
    while(g_artifact_oldest) artifact_remove(g_artifact_oldest);
    free(g_artifacts.keys); free(g_artifacts.vals); nvn_cmd_revisions_destroy(g_artifact_revisions);
    uint64_t objects,bytes; nvn_cmd_memory_stats(&objects,&bytes); assert(!objects && !bytes);
    puts("command artifacts: ownership, shared patching, typed Copy, Call/control reuse, semantic draw islands, bounded changed-child reuse, invalidation, visitor, summaries passed");
}
