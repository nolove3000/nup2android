"""Exercise production draw transport, including real queue wrap and delayed consumption."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "nxnative/dm/android"


@unittest.skipUnless(shutil.which("cc"), "host C compiler required")
class PackedDraw(unittest.TestCase):
    def test_deferred_packets(self):
        exe = (ROOT / "gfx_vk_exec.c").read_text()
        dq = (ROOT / "gfx_vk_dq.c").read_text()

        def section(src, begin, end):
            i = src.index(begin)
            return src[i:src.index(end, i)]

        code = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
#include <string.h>
#include <stdlib.h>
#include <sched.h>
#include <pthread.h>
#include <assert.h>
#include <stdio.h>
#define VKLOG(...) do { if (0) printf(__VA_ARGS__); } while (0)
typedef uint64_t VkCommandBuffer, VkDeviceSize, VkBuffer;
static struct { void (*tu_x_draw)(VkCommandBuffer, const void *); } V;
enum { OP_DQCALL=1, OP_WRAP, OP_SUBMIT, OP_PRESENT, RING=8192 };
static uint64_t g_dq_recs;
static _Atomic int ready, done;
static void wake(void) { atomic_store(&ready,1); }
static int dq_batched(uint32_t op) { return op==OP_DQCALL; }
""" + section(dq, 'typedef struct { void (*fn)(VkCommandBuffer', '#define DQ_DRAIN_SPIN_NS')
        code += section(dq, 'typedef struct { uint32_t op, size; VkCommandBuffer cb;', 'static _Atomic int g_sleeping')
        code += 'static pthread_spinlock_t g_pl;\n'
        code += section(dq, 'static uint32_t g_batch =', '// copying helpers:')
        code += section(dq, 'int vk_dq_pack_call(', 'static VKAPI_ATTR void VKAPI_CALL w_vkCmdPipelineBarrier')
        code += section(exe, 'typedef struct { uint64_t iova; uint32_t binding, range; } xubo_e;', 'static int xubo_sets(')
        code += section(exe, 'typedef struct { uint32_t size, n_sets; xubo_set u[3];', 'static int g_lane =')
        code += r"""
typedef uint32_t VkIndexType;
typedef struct { uint32_t words[5]; } VkDrawIndexedIndirectCommand;
static unsigned event;
static const xdraw_t *live;
static void xubo_call(VkCommandBuffer cb, const void *data) {
    const xubo_set *u=data;
    assert(!((uintptr_t)data % _Alignof(xubo_e)));
    if (live) {
        assert(cb==78 && event<live->n_sets);
        const xubo_set *want=&live->u[event++];
        assert(!memcmp(data,want,offsetof(xubo_set,e)+want->n*sizeof(xubo_e)));
        return;
    }
    assert(cb==77 && event++==0 && u->set==2 && u->n==1);
    assert(u->e[0].iova==0x123456789ull && u->e[0].binding==4 && u->e[0].range==32);
}
static void r_vkCmdBindVertexBuffers(VkCommandBuffer cb,uint32_t b,uint32_t count,const VkBuffer *buf,const VkDeviceSize *off) {
    if (live) {
        unsigned i=event++-live->n_sets;
        assert(cb==78 && count==1 && i<live->n_vb);
        assert(b==live->vb[i].binding && *buf==live->vb[i].buf && *off==live->vb[i].off);
        return;
    }
    assert(cb==77 && event++==1 && b==3 && count==1 && *buf==1234 && *off==0x123456789ull);
}
static void r_vkCmdBindIndexBuffer(VkCommandBuffer cb,VkBuffer ib,VkDeviceSize off,VkIndexType type) {
    if (live) {
        assert(cb==78 && event++==live->n_sets+live->n_vb);
        assert(ib==live->ib && off==live->ib_off && type==live->index_type);
        return;
    }
    assert(cb==77 && event++==2 && ib==88 && off==0x100000000ull && type==1);
}
static void r_vkCmdDrawIndexedIndirect(VkCommandBuffer cb,VkBuffer b,VkDeviceSize off,uint32_t count,uint32_t stride) {
    if (live) {
        assert(cb==78 && event++==live->n_sets+live->n_vb+!!live->ib);
        assert(b==123 && off==0x100000004ull && count==1 && stride==20);
        return;
    }
    assert(cb==77 && event++==3 && b==123 && off==0x100000004ull && count==1 && stride==20);
}
void vk_dq_call(VkCommandBuffer cb,void(*fn)(VkCommandBuffer,const void *),const void *arg,uint32_t n) {
    assert(!g_dq_swapped && n<=sizeof(xdraw_t)+16);
    fn(cb,arg);
}
""" + section(dq, 'void vk_dq_raw_vertex(', 'void vk_dq_call(')
        code += section(exe, 'typedef struct { VkBuffer args; VkDeviceSize offset; } indirect_args;', 'static int lane_quiet(')
        code += r"""
// Exercise every live array length in the same corpus as direct draws.
static void check_indirect(const xdraw_t *x) {
    _Alignas(xubo_e) uint8_t buf[sizeof(xdraw_t)+sizeof(indirect_header)+16];
    memset(buf,0xa5,sizeof buf);
    xdraw_t tmp=*x;
    indirect_source src={{123,0x100000004ull},&tmp};
    uint32_t bytes=xdraw_record_bytes(x,sizeof(indirect_header));
    assert(bytes==xdraw_bytes(x)-(16+XDRAW_TAIL)+sizeof(indirect_header));
    indirect_encode(buf,&src);
    memset(&tmp,0x5a,sizeof tmp); memset(&src,0x5a,sizeof src);
    for (size_t i=bytes;i<bytes+16;i++) assert(buf[i]==0xa5);
    live=x; event=0;
    indirect_call(78,buf);
    assert(event==x->n_sets+x->n_vb+!!x->ib+1);
    live=NULL;
}
static void test_indirect(void) {
    for (unsigned queued=0;queued<2;queued++) {
        g_dq_swapped=queued;
        xdraw_t x={.size=sizeof x,.n_sets=1,.n_vb=1,.indexed=1,.ib=88,.ib_off=0x100000000ull,.index_type=1};
        x.u[0]=(xubo_set){2,1,{{0x123456789ull,4,32}}};
        x.vb[0]=(typeof(x.vb[0])){1234,0x123456789ull,3,0};
        indirect_source src={{123,0x100000004ull},&x};
        event=0;
        indirect_queue(77,&src);
        memset(&src,0xa5,sizeof src); memset(&x,0x5a,sizeof x);
        if (queued) {
            assert(event==0);
            rec_hdr *h=(void *)(g_ring+g_reader.pos%RING);
            if (h->op==OP_WRAP) {g_reader.pos+=h->size;h=(void *)g_ring;}
            const a_call *a=(const void *)(h+1);
            assert(h->op==OP_DQCALL && a->fn==indirect_call);
            a->fn(h->cb,a+1);
            g_reader.pos+=h->size;
        }
        assert(event==4 && g_reader.pos==g_w);
    }
}
static xdraw_t expected[8];
static unsigned sent, seen, wraps;
static void receive(VkCommandBuffer cb, const void *arg) {
    const xdraw_t *x = arg, *e = &expected[seen];
    assert(cb == 99 + seen);
    assert(x->size == sizeof(*x) && x->n_sets == e->n_sets);
    assert(x->indexed == e->indexed && x->n_vb == e->n_vb);
    assert(x->ib == e->ib && x->ib_off == e->ib_off && x->index_type == e->index_type);
    assert(x->count == e->count && x->instances == e->instances && x->first == e->first);
    assert(x->vertex_offset == e->vertex_offset && x->first_instance == e->first_instance);
    for (unsigned j=0; j<x->n_sets; j++) {
        assert(x->u[j].set==e->u[j].set && x->u[j].n==e->u[j].n);
        assert(!memcmp(x->u[j].e,e->u[j].e,e->u[j].n*sizeof(xubo_e)));
    }
    assert(!memcmp(x->vb,e->vb,e->n_vb*sizeof(e->vb[0])));
    ++seen;
}
static void flush(void) {
    while (g_reader.pos < g_w) {
        rec_hdr *h=(void *)(g_ring + g_reader.pos%RING);
        if (h->op == OP_WRAP) { wraps++; g_reader.pos+=h->size; continue; }
        assert(h->op==OP_DQCALL);
        const a_call *a=(const void *)(h+1);
        assert(a->n==xdraw_bytes(&expected[seen]));
        assert(h->size == ((sizeof *h+sizeof *a+a->n+15)&~(size_t)15));
        a->fn(h->cb, a+1);
        g_reader.pos+=h->size;
    }
    assert(sent==seen);
    sent=seen=0;
}
// Two producers must never overwrite records the recorder still owns.
// Hold the reader until the tiny ring fills to force the wait path.
enum { PER_THREAD = 30000, PRODUCERS = 2 };
static void *produce(void *id) {
    uintptr_t p=(uintptr_t)id;
    for (unsigned i=0; i<PER_THREAD; ++i) {
        unsigned n=8+((i*37+p*71)%331);
        uint32_t *data=rec_begin(OP_DQCALL,p,n);
        assert(data);
        data[0]=i; data[1]=n;
        memset(data+2,(uint8_t)(i+p),n-8);
        rec_end(data);
    }
    pthread_spin_lock(&g_pl);
    atomic_store(&g_pub,g_w);
    pthread_spin_unlock(&g_pl);
    atomic_fetch_add(&done,1);
    return NULL;
}
static void stress(int cache) {
    pthread_t threads[PRODUCERS];
    unsigned seq[PRODUCERS]={0};
    g_cache_read=cache;
    g_batch=1024;
    g_wake_bytes=1LL<<40;
    g_pub=g_w;
    ready=done=0;
    for (uintptr_t i=0;i<PRODUCERS;i++)
        assert(!pthread_create(&threads[i],NULL,produce,(void *)i));
    while (!atomic_load(&ready)) sched_yield();
    uint64_t r=atomic_load(&g_reader.pos);
    while (1) {
        int ended=atomic_load(&done)==PRODUCERS;
        uint64_t pub=atomic_load(&g_pub);
        assert(pub>=r && pub-r<=RING);
        if (r==pub) {
            if (ended) break;
            sched_yield();
            continue;
        }
        rec_hdr *h=(void *)(g_ring+r%RING);
        assert(h->size && !(h->size%16) && r+h->size<=pub && r%RING+h->size<=RING);
        if (h->op==OP_WRAP) assert(r%RING+h->size==RING);
        else {
            assert(h->op==OP_DQCALL && h->cb<PRODUCERS);
            unsigned p=h->cb;
            const uint32_t *data=(const void *)(h+1);
            unsigned i=seq[p]++, n=8+((i*37+p*71)%331);
            assert(data[0]==i && data[1]==n);
            if (!(i%31)) sched_yield();
            for(unsigned j=8;j<n;j++) assert(((const uint8_t *)data)[j]==(uint8_t)(i+p));
        }
        r+=h->size;
        atomic_store_explicit(&g_reader.pos,r,memory_order_release);
    }
    for (unsigned i=0;i<PRODUCERS;i++) {
        assert(!pthread_join(threads[i],NULL));
        assert(seq[i]==PER_THREAD);
    }
    assert(r==g_w);
}
int main(void) {
    V.tu_x_draw=receive; g_ring=calloc(1,RING);
    assert(!pthread_spin_init(&g_pl,0));
    xdraw_t x={.size=sizeof(x)};
    assert(!xdraw_queue(99,&x) && !g_w);
    g_dq_swapped=1; g_cache_read=1;
    unsigned refreshes=0;
    for (unsigned k=0; k<24000; ++k) {
        g_xdraw_pack=1+(k&1);
        memset(&x,0,sizeof x);
        x.size=sizeof x; x.n_sets=k%4; x.n_vb=(k/4)%5; x.indexed=(k/20)&1;
        x.ib=k*37ull; x.ib_off=0x100000000ull+k; x.index_type=k%3;
        x.count=k+3; x.instances=1+(k%7); x.first=k*2;
        x.vertex_offset=-(int32_t)k; x.first_instance=k*13;
        for (unsigned i=0; i<x.n_vb; ++i) {
            x.vb[i].buf=0x112233445566ull+k+i;
            x.vb[i].off=0x123456780000ull-i; x.vb[i].binding=15-i;
        }
        for (unsigned i=0; i<x.n_sets; ++i) {
            x.u[i].set=3-i; x.u[i].n=(k/20+i*7)%17;
            for (unsigned j=0; j<x.u[i].n; ++j)
                x.u[i].e[j]=(xubo_e){(uint64_t)k<<32|j, 3*j+i, 128+k};
        }
        assert(xdraw_verify(&x));
        check_indirect(&x);
        if (!(k%3)) { xdraw_t reuse=x; reuse.ib=0; check_indirect(&reuse); }
        expected[sent]=x;
        uint64_t floor=g_read_floor;
        assert(xdraw_queue(99+sent,&x));
        if (g_w-floor<=RING) assert(g_read_floor==floor);
        else {
            assert(g_read_floor==g_reader.pos && g_w-g_read_floor<=RING);
            refreshes++;
        }
        ++sent;
        memset(&x,0x5a,sizeof x);
        if (sent==5) flush();
    }
    flush(); assert(wraps>100 && g_dq_recs==24000);
    assert(refreshes>100 && refreshes<g_dq_recs/2);
    memset(&x,0,sizeof x); x.size=sizeof x; x.n_vb=4; x.n_sets=3;
    for(int i=0;i<3;i++) x.u[i].n=16;
    assert(xdraw_bytes(&x)==sizeof x && !xdraw_queue(99,&x));
    expected[0]=x; xdraw_call(99,&x); assert(seen==1);
    x.u[1].n=17; assert(!xdraw_bytes(&x)); x.n_sets=4; assert(!xdraw_bytes(&x));
    x.n_sets=0; x.n_vb=5; assert(!xdraw_bytes(&x));
    assert(!vk_dq_pack_call(99,xdraw_packed_call,xdraw_encode,&x,RING));
    test_indirect(); stress(0); stress(1);
    pthread_spin_destroy(&g_pl); free(g_ring);
}
"""
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / "pack"
            flags = os.environ.get("XDRAW_TEST_FLAGS", "").split()
            subprocess.run(["cc", "-O2", "-std=gnu11", "-Wall", "-Werror", "-pthread",
                            *flags, "-x", "c", "-", "-o", str(binary)],
                           input=code, text=True, check=True)
            subprocess.run([str(binary)], check=True, timeout=15)
