#include "nvn_capture.h"
#include "nvn_hmap.h"

#ifdef __ANDROID__
static void *nq_pool_push(void) { return NULL; }
static void nq_pool_pop(void *p) { (void)p; }
void vk_registry_job_pin(uint64_t id);
void vk_registry_job_unpin(uint64_t id);
#ifdef __ANDROID__
int vk_event_gate_on(void) __attribute__((weak));
void vk_event_gate_arm(volatile uint32_t *word, uint32_t mode, uint32_t value) __attribute__((weak));
void vk_event_gate_wake(void) __attribute__((weak));
#endif
#ifdef __ANDROID__
enum { NQ_EV_TAB = 64 };
static volatile uint32_t *nq_gpu_evs[NQ_EV_TAB]; static unsigned nq_gpu_ev_n;
static volatile uint32_t *nq_cpu_evs[NQ_EV_TAB]; static unsigned nq_cpu_ev_n;
static int nq_ev_is_gpu(volatile uint32_t *e) { for(unsigned i=0;i<nq_gpu_ev_n;i++) if(nq_gpu_evs[i]==e) return 1; return 0; }
static void nq_ev_mark_gpu(volatile uint32_t *e) { if(!e || nq_ev_is_gpu(e)) return; if(nq_gpu_ev_n<NQ_EV_TAB) nq_gpu_evs[nq_gpu_ev_n++]=e; }
static int nq_ev_is_cpu_verified(volatile uint32_t *e) { if(!e || nq_ev_is_gpu(e)) return 0; for(unsigned i=0;i<nq_cpu_ev_n;i++) if(nq_cpu_evs[i]==e) return 1; return 0; }
static void nq_ev_mark_cpu(volatile uint32_t *e) { if(!e || nq_ev_is_gpu(e) || nq_ev_is_cpu_verified(e)) return; if(nq_cpu_ev_n<NQ_EV_TAB) nq_cpu_evs[nq_cpu_ev_n++]=e; }
#endif
#else
#define nq_pool_push objc_autoreleasePoolPush
#define nq_pool_pop objc_autoreleasePoolPop
void *objc_autoreleasePoolPush(void);
void objc_autoreleasePoolPop(void *);
#endif

static void nq_tex_snapshot(tex_t *copy,const tex_t *source) {
#ifdef __ANDROID__
    mtl_tex_snapshot(copy,source);
#else
    *copy=*source; mtl_tex_pin(copy->serial);
#endif
}

// Ready continuations of NVN queues share the renderer's one ordered Metal queue.
// An unresolved wait parks its queue, never the submitting CPU or another queue.
typedef struct nq_receipt { unsigned refs, published; uint64_t fence, present; } nq_receipt;
typedef struct nq_signal { volatile uint32_t *event; unsigned mode; uint32_t value; } nq_signal;
typedef struct nq_node {
    struct nq_node *next;
    // A closed prefix can run while its producer finishes the same submission.
    // The producer publishes middle and continuation under nq_mu. The worker
    // may execute middle early, but must observe ready before committing.
    struct nq_node *middle, *continuation;
    unsigned streaming, ready;
    uint8_t *bytes; size_t length, capacity;
    unsigned kind, mode, closed, waiting; volatile uint32_t *event; uint32_t value;
    uint64_t wait_fence, event_predecessor; unsigned wait_kind; const sync_t *sync_source; nq_receipt *receipt;
    nq_signal *signals; unsigned signal_count;   // NQ_COMMANDS: every event signal it records, in order (nq_event_issued at its commit)
    tex_t texture; double period; int crop[4];
} nq_node;

// Only the byte allocation survives replay. Never retain a node, a receipt or
// a guest pointer as live state. A large submission often builds the same few
// multi-MiB streams every frame. Take a buffer once, on crossing the threshold,
// and grow normally if this job turns out to be larger. No lock per command.
enum { NQ_REUSE_MIN = 128 << 10, NQ_REUSE_MAX = 16 << 20, NQ_REUSE_SLOTS = 8 };
typedef struct { uint8_t *bytes; size_t capacity; } nq_storage;
static nq_storage nq_spare[NQ_REUSE_SLOTS];
static size_t nq_spare_bytes;
static pthread_mutex_t nq_spare_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t nq_spare_once = PTHREAD_ONCE_INIT;
static int nq_spare_on, nq_spans, nq_stats, nq_prefetch, nq_layout, nq_stream;
static void nq_spare_init(void) {
    const char *e = getenv("DM_NVN_NQ_REUSE");
    nq_spare_on = !(e && atoi(e) == 0);
    e = getenv("DM_NVN_NQ_SPAN");
    nq_spans = !(e && atoi(e) == 0);
    e = getenv("DM_NVN_NQ_PREFETCH");
    long ahead = e ? strtol(e, NULL, 10) : 4;
    nq_prefetch = ahead > 64 ? 64 : ahead > 0 ? (int)ahead : 0;
#ifdef __ANDROID__
    e = getenv("DM_NVN_NQ_STREAM");
    if (!getenv("DM_NVN_CAPTURE"))
        nq_stream = e ? (!strcmp(e, "2") ? 2 : !strcmp(e, "1")) : 2;
    e = getenv("DM_NVN_NQ_LAYOUT");
    nq_layout = e ? (!strcmp(e, "2") ? 2 : !strcmp(e, "1")) : 2;
#endif
    e = getenv("DM_NVN_NQ_STATS");
    nq_stats = e && atoi(e) == 1;
}
static int nq_spare_enabled(void) {
    pthread_once(&nq_spare_once, nq_spare_init);
    return nq_spare_on;
}
// Leaf lock. Both normal and coalesced replay release under nq_mu.
// The smallest fit leaves larger blocks available for other submitters.
static nq_storage nq_take(size_t want) {
    nq_storage result = {0};
    pthread_mutex_lock(&nq_spare_mu);
    unsigned best = NQ_REUSE_SLOTS;
    for (unsigned i = 0; i < NQ_REUSE_SLOTS; ++i) {
        size_t cap = nq_spare[i].capacity;
        if (cap >= want && (!result.capacity || cap < result.capacity)) {
            best = i;
            result = nq_spare[i];
        }
    }
    if (result.bytes) {
        nq_spare[best] = (nq_storage){0};
        nq_spare_bytes -= result.capacity;
    }
    pthread_mutex_unlock(&nq_spare_mu);
    return result;
}
static void nq_release_bytes(nq_node *n) {
    uint8_t *bytes = n->bytes;
    if (n->capacity >= NQ_REUSE_MIN && n->capacity <= NQ_REUSE_MAX && nq_spare_enabled()) {
        pthread_mutex_lock(&nq_spare_mu);
        if (n->capacity <= NQ_REUSE_MAX - nq_spare_bytes) {
            for (unsigned i = 0; i < NQ_REUSE_SLOTS; ++i) {
                if (nq_spare[i].bytes) continue;
                nq_spare[i] = (nq_storage){bytes, n->capacity};
                nq_spare_bytes += n->capacity;
                bytes = NULL;
                break;
            }
        }
        pthread_mutex_unlock(&nq_spare_mu);
    }
    free(bytes);
}
typedef struct nq_owned { struct nq_owned *next; unsigned kind; uint64_t data[]; } nq_owned;
typedef struct nq_job { struct nq_job *next; nq_node *first, *last; nq_receipt *receipt; nq_owned *owned; nvn_hmap objects; uint64_t frame, id; struct nq_job *live_prev, *live_next; } nq_job;
#ifdef __ANDROID__
// Jobs with a logical ID from creation to end, in ID order (IDs are taken under g_sub_mu, where they are listed), so the first-touch list (hle_nvn.c ft_del_drain) knows
// when no job made before a texture's Finalize can still name it: queues replay round-robin and a parked one waits, so a job made later can end first. nq_live_mu is a
// leaf lock: nothing else is taken while it is held (droidplay-core 7d2c4ed7c)
static pthread_mutex_t nq_live_mu = PTHREAD_MUTEX_INITIALIZER; static nq_job *nq_live_first, *nq_live_last;
static void nq_live_add(nq_job *j) {
    pthread_mutex_lock(&nq_live_mu); j->live_prev=nq_live_last; if(nq_live_last) nq_live_last->live_next=j; else nq_live_first=j; nq_live_last=j; pthread_mutex_unlock(&nq_live_mu);
}
static void nq_live_del(nq_job *j) {
    pthread_mutex_lock(&nq_live_mu);
    if(j->live_prev) j->live_prev->live_next=j->live_next; else nq_live_first=j->live_next;
    if(j->live_next) j->live_next->live_prev=j->live_prev; else nq_live_last=j->live_prev;
    pthread_mutex_unlock(&nq_live_mu);
}
static uint64_t nvn_jobs_oldest(void) { pthread_mutex_lock(&nq_live_mu); uint64_t s=nq_live_first?nq_live_first->id:UINT64_MAX; pthread_mutex_unlock(&nq_live_mu); return s; }
static pthread_mutex_t nq_id_mu = PTHREAD_MUTEX_INITIALIZER;
static int nq_enq_fast(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_NVN_ENQ_FAST"); on = e ? (atoi(e) > 0 ? atoi(e) : 0) : 2; } return on; }
static void nq_id_assign(nq_job *j) {
    pthread_mutex_lock(&nq_id_mu);
    j->id = atomic_fetch_add(&g_nq_enqueued, 1) + 1;
    vk_registry_job_pin(j->id);
    nq_live_add(j);
    pthread_mutex_unlock(&nq_id_mu);
}
#endif
static void nq_job_free(nq_job *j) {
    for(nq_owned *o=j->owned,*next;o;o=next) { next=o->next; if(o->kind==CAP_K_PROG) mtl_prog_unpin((prog_t *)o->data); else if(o->kind==CAP_K_TEX) mtl_tex_unpin(((tex_t *)o->data)->serial); free(o); }
#ifdef __ANDROID__
    if (j->id) { nq_live_del(j); vk_registry_job_unpin(j->id); }
#endif
    free(j->objects.keys); free(j->objects.vals); free(j);
}
static int nq_snapshot_address(void *ctx,uint64_t *field,uint64_t len,int writable) { (void)ctx;(void)field;(void)len;(void)writable;return 1; }
static int nq_snapshot_object(void *ctx,int kind,uint64_t *field,uint8_t *payload,uint32_t size) {
    (void)payload;(void)size; nq_job *j=ctx; if(!*field || (kind!=CAP_K_PROG && kind!=CAP_K_TEX)) return 1;
    uint64_t key[2]={*field,(unsigned)kind}; nq_owned *o=nvn_hm_get(&j->objects,key);
    if(!o) {
        size_t bytes=kind==CAP_K_PROG?sizeof(prog_t):sizeof(tex_t); o=calloc(1,sizeof *o+bytes); if(!o) die("queue descriptor allocation failed");
        o->kind=kind; o->next=j->owned; j->owned=o;
        if(kind==CAP_K_PROG) mtl_prog_snapshot((prog_t *)o->data,(const prog_t *)(uintptr_t)*field);
        else nq_tex_snapshot((tex_t *)o->data,(const tex_t *)(uintptr_t)*field);
        nvn_hm_put(&j->objects,key,o);
    }
    *field=(uintptr_t)o->data;return 1;
}
static const cap_ops nq_snapshot_ops={nq_snapshot_address,nq_snapshot_object};
typedef struct nq_queue {
    struct nq_queue *next; uint64_t serial, physical, present; int origin;
    nq_job *first, *last; nq_receipt *tail;
} nq_queue;
static pthread_mutex_t nq_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t nq_cv = PTHREAD_COND_INITIALIZER;
static pthread_once_t nq_once = PTHREAD_ONCE_INIT;
static nq_queue *nq_queues;
static unsigned nq_building;   // nq_mu: a suffix can still contain a GPU event writer
static int nq_test_held;   // nvn_queue_test_hold: replay takes no queued work while set (unit tests only)
// The last GPU write of each event word not yet landed: its submission's fence, and for a WRITE signal the value it leaves (exact). A wait the queued value satisfies needs no
// completion: its continuation is encoded after the writer's on the one ordered Metal queue, as the next submission of one NVN queue is, and memory the writer's completion lands
// on the CPU (reports, render-target readbacks) is that same in-flight case. An ADD's result depends on the writes landing before it, so such a wait still waits for them
typedef struct nq_event_write { struct nq_event_write *next; volatile uint32_t *word; uint64_t fence; uint32_t value; int exact; } nq_event_write;
static nq_event_write *nq_event_writes;
static uint64_t nq_event_pending(volatile uint32_t *word) { for(nq_event_write *w=nq_event_writes;w;w=w->next) if(w->word==word) return w->fence; return 0; }
static nq_event_write *nq_event_write_of(volatile uint32_t *word) { nq_event_write *w=nq_event_writes; while(w && w->word!=word) w=w->next; return w; }
static void nq_event_issued(volatile uint32_t *word,uint64_t fence,unsigned mode,uint32_t value) {
    nq_event_write *w=nq_event_write_of(word);
    if(!w) { w=calloc(1,sizeof *w); if(!w) die("event ordering allocation failed"); w->word=word; w->next=nq_event_writes; nq_event_writes=w; }
    w->fence=fence; w->value=value; w->exact=mode==0;
}

enum { NQ_COMMANDS, NQ_EVENT, NQ_SYNC, NQ_FENCE, NQ_PRESENT };
// Live, bounded replay evidence; set the budget to0 then N to rearm after boot.
// The default path performs no clocks or logging. A parked queue is never bypassed on timeout.
static void nq_trace(const char *what,const nq_queue *q,const nq_job *j,const nq_node *n,uint64_t fence) {
#ifdef SEQ
    SEQ("queue %s q %llu job %llu kind %u event %p mode %u target %u current %u fence %llu", what,
        (unsigned long long)q->serial, (unsigned long long)j->id, n->kind, (const void *)n->event, n->mode, n->value,
        n->event ? atomic_load_explicit((_Atomic uint32_t *)n->event,memory_order_acquire) : 0, (unsigned long long)fence);
#endif
#ifdef __ANDROID__
    static int previous=-1,left;
    const char *e=getenv("DM_NVN_QUEUE_DIAG"); int budget=e?atoi(e):0;
    if(budget<0) budget=0; if(budget>64) budget=64;
    if(budget!=previous) { previous=budget; left=budget; }
    if(!left) return; left--;
    LOG("[nvn queue] %s queue=%llu job=%llu frame=%llu kind=%u event=%p mode=%u target=%u current=%u fence=%llu",
        what,(unsigned long long)q->serial,(unsigned long long)j->id,(unsigned long long)j->frame,n->kind,(const void *)n->event,n->mode,n->value,
        n->event?atomic_load_explicit((_Atomic uint32_t *)n->event,memory_order_acquire):0,(unsigned long long)fence);
#else
    (void)what;(void)q;(void)j;(void)n;(void)fence;
#endif
}

static nq_receipt *nq_new(void) { nq_receipt *r=calloc(1,sizeof *r); if(!r) die("queue receipt allocation failed"); r->refs=1; return r; }
static void nq_put(nq_receipt *r) { if(r && !--r->refs) free(r); }
static void nq_set_sync(sync_t *s,nq_receipt *r) { if(s->fenced==3) nq_put((nq_receipt *)(uintptr_t)s->fence); r->refs++; s->fence=(uintptr_t)r; s->fenced=3; }
void nvn_sync_release(sync_t *s) { if (!nvn_logical_queues_on()) return; pthread_mutex_lock(&nq_mu); if(s->fenced==3) nq_put((nq_receipt *)(uintptr_t)s->fence); s->fenced=0; s->fence=0; pthread_mutex_unlock(&nq_mu); }
static nq_queue *nq_get(queue_t *q) {
    nq_queue *p=nq_queues; while(p && p->serial!=q->serial) p=p->next;
    if(!p) { p=calloc(1,sizeof *p); if(!p) die("queue state allocation failed"); p->serial=q->serial; p->origin=q->origin_ll; p->next=nq_queues; nq_queues=p; }
    return p;
}
static void nq_publish(nq_receipt *r,uint64_t fence) {
    r->fence=fence; r->published=1; pthread_cond_broadcast(&nq_cv);
#ifdef SEQ
    SEQ("receipt %p published GPU fence %llu", (void *)r, (unsigned long long)fence);
#endif
}
static int nq_predicate(uint32_t current,unsigned mode,uint32_t target) { return mode==0 ? current==target : (uint32_t)(current-target)<0x80000000u; }
static int nq_sync_encoded(const sync_t *s,uint64_t *fence) {
    if(s->fenced==3) { nq_receipt *r=(nq_receipt *)(uintptr_t)s->fence; if(!r->published) return 0; *fence=r->fence; return 1; }
    if(!s->fenced) return 0; *fence=s->fence; return 1;
}
void nvn_queue_gpu_progress(void) {
    if (!nvn_logical_queues_on()) return;
    pthread_mutex_lock(&nq_mu); uint64_t done=mtl_completed_fence(); nq_event_write **p=&nq_event_writes;
    while(*p) { nq_event_write *w=*p; if(w->fence<=done) { *p=w->next; free(w); } else p=&w->next; }
    pthread_cond_broadcast(&nq_cv); pthread_mutex_unlock(&nq_mu);
}
static void nq_event_publish(volatile uint32_t *word,unsigned mode,uint32_t value,uint64_t gpu_fence) {
    if (!nvn_logical_queues_on()) {
        if(mode==1) atomic_fetch_add_explicit((_Atomic uint32_t *)word,value,memory_order_release);
        else atomic_store_explicit((_Atomic uint32_t *)word,value,memory_order_release);
        return;
    }
    pthread_mutex_lock(&nq_mu);
    if(mode==1) atomic_fetch_add_explicit((_Atomic uint32_t *)word,value,memory_order_release);
    else atomic_store_explicit((_Atomic uint32_t *)word,value,memory_order_release);
#ifdef __ANDROID__
    if(!gpu_fence) nq_ev_mark_cpu(word); else nq_ev_mark_gpu(word);
#endif
    atomic_thread_fence(memory_order_seq_cst);
    // Latch waits already reached: a subsequent signal must not erase a release.
    for(nq_queue *q=nq_queues;q;q=q->next) if(q->first && q->first->first) {
        nq_node *n=q->first->first;
        if(n->kind==NQ_EVENT && n->waiting && n->event==word && (gpu_fence ? gpu_fence>=n->event_predecessor : nq_event_pending(word)<=mtl_completed_fence()) && nq_predicate(atomic_load_explicit((_Atomic uint32_t *)word,memory_order_acquire),n->mode,n->value)) { n->event=NULL; n->wait_fence=gpu_fence; }
    }
    pthread_cond_broadcast(&nq_cv); pthread_mutex_unlock(&nq_mu);
#ifdef __ANDROID__
    if (vk_event_gate_wake) vk_event_gate_wake();
#endif
}
void nvn_event_publish(volatile uint32_t *word,unsigned mode,uint32_t value) { nq_event_publish(word,mode,value,0); }
void nvn_event_publish_gpu(volatile uint32_t *word,unsigned mode,uint32_t value,uint64_t fence) { nq_event_publish(word,mode,value,fence); }
#ifdef __ANDROID__
void nvn_event_gate_blacklist(volatile uint32_t *e) { pthread_mutex_lock(&nq_mu); nq_ev_mark_gpu(e); pthread_mutex_unlock(&nq_mu); }
#endif
static void nq_snapshot_sync(nq_node *n,const sync_t *s) {
    n->wait_kind=s->fenced; n->wait_fence=s->fence;
    if(s->fenced==3) { n->receipt=(nq_receipt *)(uintptr_t)s->fence; n->receipt->refs++; }
}
typedef struct { uint64_t wall, cpu, instr, cycles, sys; } nq_cost;
static nq_cost nq_cost_begin(void) {
    nq_cost c={.wall=now_ns(),.cpu=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID),.sys=thr_sys_ns()};
    thr_counts(&c.instr,&c.cycles); return c;
}
static void nq_cost_end(nq_cost c) {
    uint64_t dw=now_ns()-c.wall, dc=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)-c.cpu, ins, cyc; thr_counts(&ins,&cyc);
    atomic_fetch_add(&g_nvn_ns,dw); atomic_fetch_add(&g_sub_wall_ns,dw); atomic_fetch_add(&g_cum_sub_wall_ns,dw);
    atomic_fetch_add(&g_sub_cpu_ns,dc); atomic_fetch_add(&g_cum_sub_cpu_ns,dc);
    atomic_fetch_add(&g_sub_instr,ins-c.instr); atomic_fetch_add(&g_cum_sub_instr,ins-c.instr);
    atomic_fetch_add(&g_cum_sub_cyc,cyc-c.cycles); atomic_fetch_add(&g_cum_sub_sys_ns,thr_sys_ns()-c.sys);
}
static void *nq_worker(void *unused) {
    (void)unused; pthread_setname_np("NVN queue replay");
#ifdef __ANDROID__
    dm_perf_replay_thread();
#else
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
#endif
    uint64_t frame=UINT64_MAX;
    for(;;) {
        pthread_mutex_lock(&nq_mu); nq_queue *q=NULL; nq_node *n=NULL; nq_job *j=NULL;
        for(;;) {
        scan_again:;
            if(nq_test_held) { pthread_cond_wait(&nq_cv,&nq_mu); continue; }
            int mapped_event_wait=0;
            for(q=nq_queues;q;q=q->next) {
                j=q->first; if(!j) continue; n=j->first;
                if(!n) { nq_publish(j->receipt,q->physical); q->first=j->next; if(!q->first) q->last=NULL; nq_put(j->receipt);
                    pthread_mutex_unlock(&nq_mu); pthread_mutex_lock(&g_sub_mu); void *pool=nq_pool_push(); nq_job_free(j); nq_pool_pop(pool); pthread_mutex_unlock(&g_sub_mu); pthread_mutex_lock(&nq_mu); goto scan_again; }
                if(n->kind==NQ_EVENT && n->event) {
                    uint64_t predecessor=nq_event_pending(n->event);
                    if(!n->waiting) n->event_predecessor=predecessor;
                    // The queued GPU write satisfies the wait: the GPU runs this continuation after it (nq_event_write). Ocarina of Time waits on about 25 events a frame; each wait
                    // for the writer's completion left the GPU idle while the host encoded the next submission, 2 ms of its 14.5 ms frame, which its dynamic resolution read as work
                    nq_event_write *queued=predecessor>mtl_completed_fence() ? nq_event_write_of(n->event) : NULL;
                    if(queued && queued->exact && nq_predicate(queued->value,n->mode,n->value)) { n->wait_fence=predecessor; nq_trace("wait-encoded",q,j,n,predecessor); break; }
                    if(predecessor>mtl_completed_fence() || !nq_predicate(atomic_load_explicit((_Atomic uint32_t *)n->event,memory_order_acquire),n->mode,n->value)) { if(!n->waiting) nq_trace("park",q,j,n,predecessor); n->waiting=1; mapped_event_wait=1; continue; }
                }
                if(n->kind==NQ_SYNC) {
                    if(n->receipt && !n->receipt->published) { if(!n->waiting) nq_trace("park",q,j,n,0); n->waiting=1; continue; }
                    // Targets are immutable snapshots. One Metal queue orders an encoded producer before this continuation. A sync not yet fenced when the wait was submitted
                    // (wait_kind 0) is a snapshot of nothing to wait for, and the wait passes. Sparking! ZERO, on one NVN queue, waits on a sync before that queue's own first
                    // fence of it at its first load, which runs on the console; parked here, the fence behind the wait never published and its SyncWait stalled the game (#1808)
                }
                break;
            }
            if(q) break;
#ifdef __ANDROID__
            // Pass 2 (DM_VK_EVENT_GATE=1): only when NO queue has ready work, pick a parked queue whose wait is on a pure CPU-written event
            // (no in-flight GPU writer and no queued OP_SIGNAL_EVENT for that word anywhere in nq_queues), arm a held CPU gate, and pre-record!
            if(mapped_event_wait && !nq_building && vk_event_gate_on && vk_event_gate_arm && vk_event_gate_on()) {
                for(nq_queue *gq=nq_queues;gq;gq=gq->next) {
                    nq_job *gj=gq->first; if(!gj||!gj->first) continue;
                    nq_node *gn=gj->first;
                    if(gn->kind!=NQ_EVENT || !gn->event) continue;
                    if(nq_event_pending(gn->event)>mtl_completed_fence()) continue;
                    int gpu_sig=0;
                    for(nq_queue *sq=nq_queues;sq && !gpu_sig;sq=sq->next)
                        for(nq_job *sj=sq->first;sj && !gpu_sig;sj=sj->next)
                            for(nq_node *sn=sj->first;sn && !gpu_sig;sn=sn->next)
                                for(unsigned si=0;si<sn->signal_count;si++) if(sn->signals[si].event==gn->event) { gpu_sig=1; break; }
                    if(!gpu_sig && nq_ev_is_cpu_verified(gn->event)) {
                        vk_event_gate_arm(gn->event,gn->mode,gn->value);
                        nq_trace("event-gate",gq,gj,gn,0);
                        gn->event=NULL; gn->waiting=0;
                        q=gq; j=gj; n=gn;
                        break;
                    }
                }
                if(q) break;
            }
#endif
            // NVN events can also be changed by plain stores through mapped pool memory.
            // A bounded notification poll only while such a word is awaited complements API/callback wakes.
            if(mapped_event_wait) { struct timespec tick={0,100000}; pthread_cond_timedwait_relative_np(&nq_cv,&nq_mu,&tick); }
            else pthread_cond_wait(&nq_cv,&nq_mu);
        }
        if(n->waiting) nq_trace("resume",q,j,n,n->receipt?n->receipt->fence:n->wait_fence);
#ifdef __ANDROID__
        if(n->kind==NQ_EVENT && n->waiting && n->event && !n->wait_fence && n->event_predecessor<=mtl_completed_fence()) nq_ev_mark_cpu(n->event);
#endif
        j->first=n->next; if(!j->first) j->last=NULL;
#ifdef SEQ
        SEQ("replay pick queue %llu job %llu frame %llu kind %u", (unsigned long long)q->serial, (unsigned long long)j->id, (unsigned long long)j->frame, n->kind);
#endif
        // Round-robin ready queues: a continually fed independent producer cannot starve another queue.
        if(q->next) { nq_queue **link=&nq_queues; while(*link!=q) link=&(*link)->next; *link=q->next; nq_queue *tail=nq_queues; while(tail->next) tail=tail->next; tail->next=q; q->next=NULL; }
        if(n->kind==NQ_SYNC || n->kind==NQ_EVENT) { uint64_t f=n->receipt?n->receipt->fence:n->wait_fence; if(f>q->physical) q->physical=f; }
        if(n->kind==NQ_FENCE) nq_publish(n->receipt,q->physical);
        pthread_mutex_unlock(&nq_mu);
        uint64_t fence=0, present=0;
        if(n->kind==NQ_COMMANDS || n->kind==NQ_PRESENT) {
            dm_host_mutex_lock(&g_sub_mu); void *pool=nq_pool_push();
#ifdef SEQ
            SEQ("replay locked queue %llu job %llu", (unsigned long long)q->serial, (unsigned long long)j->id);
#endif
            dm_host_work++; mtl_prepare(); dm_host_work--;
            gfx_enter(); nq_cost cost=nq_cost_begin();
#ifdef SEQ
            SEQ("replay start queue %llu job %llu frame %llu kind %u bytes %zu", (unsigned long long)q->serial, (unsigned long long)j->id, (unsigned long long)j->frame, n->kind, n->length);
#endif
#ifdef __ANDROID__
            __atomic_store_n(&g_replaying,j->id,__ATOMIC_RELAXED);
#endif
            if(frame!=j->frame) { frame=j->frame; mtl_set_frame(frame); }
            mtl_queue_activate(q->serial); mtl_set_queue_origin_lower_left(q->origin);
            if(n->kind==NQ_COMMANDS) {
                static int x_coal=-1;
                if(x_coal<0) { const char *e=getenv("DM_NVN_NQ_COALESCE"); x_coal=e?atoi(e):64; if(x_coal>64) x_coal=64; }
                nq_node *coal[64]; unsigned ncoal=0; coal[ncoal++]=n;
                nq_receipt *pfence[64]; unsigned npfence=0;
                nq_job *djobs[64]; unsigned ndjobs=0;
                uint64_t handle=(uintptr_t)n->bytes;
                nvn_cap_submit(1,&handle);
                mtl_sub_begin(); ft_del_drain(); nvn_ft_poll(); mtl_sub_index(&handle,1);
                mtl_exec_rest(NULL,0); mtl_exec(n->bytes);
                if (n->streaming) {
                    // The fast producer needs no g_sub_mu to finish the list.
                    // Even if both buffers are ready, consume them in order and
                    // retain the same submission through the last one.
                    for (;;) {
                        pthread_mutex_lock(&nq_mu);
                        while (!n->middle && !n->ready) pthread_cond_wait(&nq_cv, &nq_mu);
                        int final = !n->middle;
                        nq_node *piece = final ? n->continuation : n->middle;
                        n->middle = NULL;
                        pthread_mutex_unlock(&nq_mu);
                        if (piece) {
                            mtl_exec(piece->bytes);
                            nq_release_bytes(piece);
                            free(piece->signals);
                            free(piece);
                        }
                        if (final) break;
                    }
                }
                while(x_coal>1 && ncoal<(unsigned)x_coal && npfence<64 && ndjobs<64) {
                    pthread_mutex_lock(&nq_mu);
                    nq_job *j2=q->first;
                    if(j2==j && !j2->first) j2=j->next;
                    if(!j2 || j2->frame!=j->frame) { pthread_mutex_unlock(&nq_mu); break; }
                    if(!j2->first) {
                        /* j2 is a subsequent empty job; unlink it from j (or predecessor) */
                        nq_job **lp=&q->first; while(*lp && *lp!=j2) lp=&(*lp)->next;
                        if(*lp==j2) { *lp=j2->next; if(q->last==j2) q->last=(lp==&q->first)?NULL:(nq_job *)((char *)lp - offsetof(nq_job, next)); }
                        djobs[ndjobs++]=j2;
                        pthread_mutex_unlock(&nq_mu);
                        continue;
                    }
                    nq_node *n2=j2->first;
                    if(n2->kind==NQ_EVENT && n2->event) {
                        int sat=0;
                        for(unsigned ci=0; ci<ncoal; ci++)
                            for(unsigned si=0; si<coal[ci]->signal_count; si++)
                                if(coal[ci]->signals[si].event==n2->event && nq_predicate(coal[ci]->signals[si].value,n2->mode,n2->value)) sat=1;
                        if(!sat) {
                            uint64_t pred=nq_event_pending(n2->event);
                            nq_event_write *queued=pred>mtl_completed_fence() ? nq_event_write_of(n2->event) : NULL;
                            if(queued && queued->exact && nq_predicate(queued->value,n2->mode,n2->value)) sat=1;
                            else if(pred<=mtl_completed_fence() && nq_predicate(atomic_load_explicit((_Atomic uint32_t *)n2->event,memory_order_acquire),n2->mode,n2->value)) sat=1;
                        }
                        if(!sat) { pthread_mutex_unlock(&nq_mu); break; }
                        j2->first=n2->next; if(!j2->first) j2->last=NULL;
                        pthread_mutex_unlock(&nq_mu);
                        free(n2); continue;
                    }
                    if(n2->kind==NQ_SYNC) {
                        if(n2->receipt && !n2->receipt->published) { pthread_mutex_unlock(&nq_mu); break; }
                        j2->first=n2->next; if(!j2->first) j2->last=NULL;
                        if(n2->receipt) nq_put(n2->receipt);
                        pthread_mutex_unlock(&nq_mu);
                        free(n2); continue;
                    }
                    if(n2->kind==NQ_FENCE) {
                        j2->first=n2->next; if(!j2->first) j2->last=NULL;
                        pfence[npfence++]=n2->receipt;
                        pthread_mutex_unlock(&nq_mu);
                        free(n2); continue;
                    }
                    if(n2->kind==NQ_COMMANDS) {
                        if (n2->streaming) { pthread_mutex_unlock(&nq_mu); break; }
                        j2->first=n2->next; if(!j2->first) j2->last=NULL;
                        coal[ncoal++]=n2;
                        pthread_mutex_unlock(&nq_mu);
                        uint64_t h2=(uintptr_t)n2->bytes;
                        nvn_cap_submit(1,&h2);
                        mtl_sub_coalesce_bar();
                        mtl_sub_index(&h2,1);
                        mtl_exec_rest(NULL,0); mtl_exec(n2->bytes);
                        continue;
                    }
                    pthread_mutex_unlock(&nq_mu);
                    break;
                }
                #ifdef SEQ
                SEQ("commit start queue %llu job %llu nodes %u", (unsigned long long)q->serial, (unsigned long long)j->id, ncoal);
#endif
                fence=mtl_sub_commit();
#ifdef SEQ
                SEQ("coalesced queue %llu job %llu frame %llu nodes %u jobtails %u fences %u -> GPU fence %llu",
                    (unsigned long long)q->serial, (unsigned long long)j->id, (unsigned long long)j->frame,
                    ncoal, ndjobs, npfence, (unsigned long long)fence);
#endif
                if(ncoal>1 || npfence || ndjobs) {
                    pthread_mutex_lock(&nq_mu);
                    q->physical=fence;
                    for(unsigned ci=1; ci<ncoal; ci++) {
                        for(unsigned si=0; si<coal[ci]->signal_count; si++)
                            nq_event_issued(coal[ci]->signals[si].event,fence,coal[ci]->signals[si].mode,coal[ci]->signals[si].value);
                        if(coal[ci]->receipt) nq_put(coal[ci]->receipt);
                        free(coal[ci]->signals); nq_release_bytes(coal[ci]); free(coal[ci]);
                    }
                    for(unsigned fi=0; fi<npfence; fi++) { nq_publish(pfence[fi],fence); nq_put(pfence[fi]); }
                    for(unsigned di=0; di<ndjobs; di++) { nq_publish(djobs[di]->receipt,fence); nq_put(djobs[di]->receipt); }
                    pthread_cond_broadcast(&nq_cv);
                    pthread_mutex_unlock(&nq_mu);
                    for(unsigned di=0; di<ndjobs; di++) nq_job_free(djobs[di]);
                }
            } else {
                nvn_cap_present(&n->texture,n->crop);
                present=mtl_present(&n->texture,n->period,n->crop); mtl_tex_unpin(n->texture.serial);
            }
#ifdef __ANDROID__
            if(n->kind==NQ_COMMANDS) dm_perf_replay_work(j->frame,cost.wall,now_ns());
            __atomic_store_n(&g_replaying,0,__ATOMIC_RELAXED);
#endif
            nq_cost_end(cost); gfx_leave(); nq_pool_pop(pool); pthread_mutex_unlock(&g_sub_mu);
        }
        pthread_mutex_lock(&nq_mu); if(n->kind==NQ_PRESENT) { q->present=present; j->receipt->present=present; } if(fence) { q->physical=fence; for(unsigned i=0;i<n->signal_count;i++) { nq_event_issued(n->signals[i].event,fence,n->signals[i].mode,n->signals[i].value); nq_trace("signal-encoded",q,j,n,fence); } } if(n->receipt) nq_put(n->receipt); free(n->signals); nq_release_bytes(n); free(n); pthread_cond_broadcast(&nq_cv); pthread_mutex_unlock(&nq_mu);
    }
    return NULL;
}
static void nq_start(void) {
    pthread_t t; pthread_attr_t attr; pthread_attr_init(&attr);
#ifdef __ANDROID__
    pthread_attr_setstacksize(&attr,8u<<20);
#endif
    if(pthread_create(&t,&attr,nq_worker,NULL)) die("NVN queue worker failed");
    pthread_attr_destroy(&attr); pthread_detach(t);
}
static nq_node *nq_append(nq_job *j,unsigned kind) { nq_node *n=calloc(1,sizeof *n); if(!n) die("queue continuation allocation failed"); n->kind=kind; if(j->last) j->last->next=n; else j->first=n; j->last=n; return n; }
// Geometric growth: rounding the capacity up to the next 4 KB made every page of a node a realloc that copied the whole node (scudo moves a block past its size class), so a
// 300 KB OoT village node cost about 75 copies, ~11 MB of memcpy, on the game's presentation thread while it held g_sub_mu (simpleperf P1 2026-12-02: 63% of that thread,
// ~2 ms a frame). Doubling copies each byte at most about twice. DM_NVN_NQ_GROW=1 (start-up; off by default): doubling; otherwise the page rounding as before
static int nq_grow_geometric(void) { static int on=-1; if(on<0) { const char *e=getenv("DM_NVN_NQ_GROW"); on=!(e && !atoi(e)); } return on; }
static void nq_grow(nq_node *n, size_t want) {
    if (n->capacity < NQ_REUSE_MIN && want >= NQ_REUSE_MIN &&
        want <= NQ_REUSE_MAX && nq_spare_enabled()) {
        nq_storage spare = nq_take(want);
        if (spare.bytes) {
            if (n->length) memcpy(spare.bytes, n->bytes, n->length);
            free(n->bytes);
            n->bytes = spare.bytes;
            n->capacity = spare.capacity;
            return;
        }
    }
    size_t cap = n->capacity < 4096 ? 4096 : n->capacity;
    if (want > SIZE_MAX / 2) die("queue command stream too large");
    if (nq_grow_geometric()) {
        while (cap < want) cap *= 2;
    } else {
        cap = (want + 4095) & ~(size_t)4095;
    }
    uint8_t *bytes = realloc(n->bytes, cap);
    if (!bytes) die("queue commands allocation failed");
    n->bytes = bytes;
    n->capacity = cap;
}
static void nq_bytes(nq_node *n, const void *bytes, size_t length) {
    if (length > n->capacity - n->length) {
        if (length > SIZE_MAX - n->length) die("queue command stream too large");
        nq_grow(n, n->length + length);
    }
    memcpy(n->bytes + n->length, bytes, length);
    n->length += length;
}
static void nq_signal_add(nq_node *n,nq_signal s) {
    if(!(n->signal_count&(n->signal_count-1))) { n->signals=realloc(n->signals,(n->signal_count?2*n->signal_count:1)*sizeof *n->signals); if(!n->signals) die("queue signals allocation failed"); } // NOLINT(bugprone-suspicious-realloc-usage): allocation failure aborts
    n->signals[n->signal_count++]=s;
}
static void nq_end(nq_job *j) { if(j->last && j->last->kind==NQ_COMMANDS && !j->last->closed) { op_hdr end={OP_END,8}; nq_bytes(j->last,&end,8); j->last->closed=1; } }
// One record of a recording, copied into the job (its object pointers snapshotted); waits and fences cut the job. A signal does not: its value is published when the commands
// it is among complete (mtl_sub_event), and a wait on it is ordered by that value or, while it is in flight, by the fence of those commands (nq_event_write), so the node keeps
// every signal it records. Each node is a Metal command buffer of its own, so a cut ends the open render pass: BioShock Infinite signals an event per occlusion query, and a cut
// at each took its title screen from 88 to 189 passes a frame and from 734 MB to 2.58 GB of attachment loads (issue #2112)
static void nq_record_one(nq_job *j,const uint8_t *p,op_hdr h) {
    const uint8_t *a=p+8;
    if(h.op==OP_END || h.op==OP_JUMP || h.op==OP_CALL) die("NVN command list: a %s record inside a recording's piece at %p",h.op==OP_END?"END":h.op==OP_JUMP?"JUMP":"CALL",(const void *)p);
    if(h.op==OP_WAIT_EVENT || h.op==OP_WAIT_SYNC || h.op==OP_FENCE_SYNC) {
        nq_end(j); nq_node *n=nq_append(j,h.op==OP_WAIT_EVENT?NQ_EVENT:h.op==OP_WAIT_SYNC?NQ_SYNC:NQ_FENCE);
        if(h.op==OP_WAIT_EVENT) { memcpy(&n->event,a,8); memcpy(&n->mode,a+8,4); memcpy(&n->value,a+12,4); }
        else { memcpy(&n->sync_source,a,8); if(h.op==OP_FENCE_SYNC) n->receipt=nq_new(); }
    } else {
        nq_node *n=j->last; if(!n || n->kind!=NQ_COMMANDS || n->closed) n=nq_append(j,NQ_COMMANDS);
        size_t offset=n->length; nq_bytes(n,p,h.size); if(!n->bytes) die("queue commands: a record of %u bytes",h.size);
        if(!cap_rec_fields(h.op,n->bytes+offset+8,h.size,&nq_snapshot_ops,j)) die("queue snapshot: unknown command %u",h.op);
        if(h.op==OP_SIGNAL_EVENT) {
            nq_signal sig; memcpy(&sig.event,a,8); memcpy(&sig.mode,a+8,4); memcpy(&sig.value,a+12,4); nq_signal_add(n,sig);
#ifdef __ANDROID__
            pthread_mutex_lock(&nq_mu); nq_ev_mark_gpu(sig.event); pthread_mutex_unlock(&nq_mu);
#endif
        }
    }
}
// A compact record (nvn_obj.h OPC_*) goes into the job as the canonical records it stands for
static void nq_record(nq_job *j,const uint8_t *p,op_hdr h) {
    if(!rec_compact(h.op)) { nq_record_one(j,p,h); return; }
    uint8_t x[REC_EXPAND_MAX] __attribute__((aligned(8))); size_t n=rec_expand(p,x);
    for(size_t o=0;o<n;) { op_hdr c; memcpy(&c,x+o,8); nq_record_one(j,x+o,c); o+=c.size; }
}
// A run of canonical records whose only capture callbacks are no-op address
// visits can be copied at once. Sizes include the eight-byte op header. Keep
// cap_rec_fields' minimum payload checks. Compact, object, control, event and
// unfamiliar records continue through nq_record, even in the middle of a run.
static inline int nq_plain(op_hdr h) {
    switch (h.op) {
    case OP_DRAW_IDX:
        return h.size >= 40;
    case OP_BIND_UBO: case OP_BIND_SSBO:
    case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG:
        return h.size >= 32;
    case OP_BIND_UBO_SMALL: case OP_BIND_VBUF1:
        return h.size >= 24;
    case OP_DRAW: case OP_DISPATCH: case OP_BIND_TEX1: case OP_BIND_STATE:
    case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_SCISSOR: case OP_VIEWPORTS:
    case OP_STENCIL: case OP_BARRIER: case OP_NATIVE_HINT: case OP_PUSH_CONST:
        return 1;
    default:
        return 0;
    }
}
static void nq_span(nq_job *j, const uint8_t *p, size_t size) {
    nq_node *n = j->last;
    if (!n || n->kind != NQ_COMMANDS || n->closed) n = nq_append(j, NQ_COMMANDS);
    nq_bytes(n, p, size);
}
// Hint the first few lines of a future piece while validating the current one.
// Stop at the segment boundary. Only the consuming cursor follows links and
// reads the record header of a CTL_ONE (its encoded length is a sentinel).
static inline const uint8_t *nq_hint_piece(const uint8_t *entry) {
    uint64_t v;
    memcpy(&v, entry, sizeof v);
    if (!ctl_is_chunk(ctl_kind(v))) return NULL;
    const uint8_t *p = ctl_addr(v);
    size_t len = ctl_len(v);
    if (p && len) {
        __builtin_prefetch(p);
        if (len != CTL_ONE && len > 64) {
            __builtin_prefetch(p + 64);
            if (len > 128) __builtin_prefetch(p + 128);
            if (len > 192) __builtin_prefetch(p + 192);
        }
    }
    return (v & CTL_LAST) ? NULL : entry + sizeof v;
}
static const uint8_t *nq_prime(const uint8_t *entry, int ahead) {
    if (!ahead) return NULL;
    for (int i = 0; i < ahead && entry; ++i) entry = nq_hint_piece(entry);
    return entry;
}
// Layout records include the header. Compare every byte, even padding. The
// source can be 8-byte aligned, so use memcpy for the unaligned vector loads.
static inline int nq_layout_equal(const uint8_t *a, const uint8_t *b, size_t n) {
#if defined(__aarch64__) || defined(NQ_TEST_LAYOUT_VECTOR)
    if (n == 80 || n == 144) {
        typedef uint64_t pair64 __attribute__((vector_size(16)));
        pair64 x, y, diff = {0, 0};
        for (unsigned i = 0; i < 80; i += 16) {
            memcpy(&x, a + i, 16);
            memcpy(&y, b + i, 16);
            diff |= x ^ y;
        }
        if (n == 144) for (unsigned i = 80; i < 144; i += 16) {
            memcpy(&x, a + i, 16);
            memcpy(&y, b + i, 16);
            diff |= x ^ y;
        }
        return !(diff[0] | diff[1]);
    }
#endif
    return !memcmp(a, b, n);
}
// A handle is the recording's control list (nvn_obj.h ctl_e): its pieces of records, its links to more control memory. Calls were copied in when they were recorded
static void nq_enqueue(nq_queue *q,nq_job *j);
static void nq_resolve_syncs(nq_job *j) {
    for(nq_node *node=j->first;node;node=node->next) if(node->sync_source) {
        if(node->kind==NQ_FENCE) nq_set_sync((sync_t *)node->sync_source,node->receipt); else nq_snapshot_sync(node,node->sync_source);
        node->sync_source=NULL;
    }
}

// Only the original job is queued, pinned and eventually retired. A producer
// working on the remaining pieces keeps the snapshot map and the same job ID.
// Its private suffix never appears in the list of live jobs.
typedef struct {
    queue_t *queue;
    nq_node *prefix;
    nq_job *job, suffix;
    size_t prefix_bytes;
    int eligible, send_middle;
} nq_stream_state;

static nq_job *nq_stream_start(nq_stream_state *s, nq_job *j) {
    s->eligible = 0;
    nq_node *prefix = j->last;
    // Never move a signal or a fence past a wait. Allow only leading waits
    // and the first contiguous run of commands on an otherwise empty queue.
    for (nq_node *n = j->first; n != prefix; n = n->next)
        if (n->kind != NQ_EVENT && n->kind != NQ_SYNC) return j;
    pthread_mutex_lock(&nq_mu);
    nq_queue *q = nq_get(s->queue);
    if (q->first) { pthread_mutex_unlock(&nq_mu); return j; }
    s->job = j;
    s->send_middle = nq_stream == 2;
    s->prefix = prefix;
    s->prefix_bytes = prefix->length;
    nq_end(j);
    s->suffix.frame = j->frame;
    s->suffix.id = j->id;
    s->suffix.objects = j->objects;
    s->suffix.owned = j->owned;
    prefix->streaming = 1;
    nq_building++;
    nq_resolve_syncs(j);
    nq_enqueue(q, j);
    pthread_mutex_unlock(&nq_mu);
    return &s->suffix;
}

// Hand off at most one more complete piece of the same command block.
// A wait, a fence or any other node belongs to the ordinary suffix.
static void nq_stream_middle(nq_stream_state *s) {
    nq_job *job = &s->suffix;
    nq_node *piece = job->first;
    if (!piece || piece != job->last || piece->kind != NQ_COMMANDS || piece->closed) {
        s->send_middle = 0;
        return;
    }
    if (piece->length < (256u << 10)) return;
    s->send_middle = 0;
    s->prefix_bytes += piece->length;
    nq_end(job);
    job->first = job->last = NULL;
    pthread_mutex_lock(&nq_mu);
    for (unsigned i = 0; i < piece->signal_count; ++i) nq_signal_add(s->prefix, piece->signals[i]);
    s->prefix->middle = piece;
    pthread_cond_broadcast(&nq_cv);
    pthread_mutex_unlock(&nq_mu);
}

static void nq_stream_finish(nq_stream_state *s) {
    nq_job *job = s->job, *suffix = &s->suffix;
    nq_node *prefix = s->prefix;
    pthread_mutex_lock(&nq_mu);
    nq_resolve_syncs(suffix);
    nq_node *rest = suffix->first;
    if (rest && rest->kind == NQ_COMMANDS) {
        // All buffers form one logical command block with a single fence.
        prefix->continuation = rest;
        suffix->first = rest->next;
        rest->next = NULL;
        for (unsigned i = 0; i < rest->signal_count; ++i) nq_signal_add(prefix, rest->signals[i]);
    }
    job->objects = suffix->objects;
    job->owned = suffix->owned;
    if (suffix->first) {
        // The worker may already have removed the prefix from the queue.
        if (job->last) job->last->next = suffix->first;
        else job->first = suffix->first;
        job->last = suffix->last;
    }
    nq_building--;
    prefix->ready = 1;
    pthread_cond_broadcast(&nq_cv);
    pthread_mutex_unlock(&nq_mu);
}

static void nq_flatten_pieces(nq_job *j, const uint8_t *list, nq_stream_state *stream) {
    // Only compare immutable source records within this handle. Vulkan replaces
    // the attribute array and updates a stream range. Repeating the exact same
    // write to either is idempotent. Never infer equality from the source address.
    int layout = nq_layout;
    const int spans = nq_spans || layout;
    const uint8_t *last[2] = {NULL, NULL};
    unsigned sizes[2] = {0, 0};
    unsigned elided = 0, saved = 0, misses = 0, pause = 0, pauses = 0;
    const uint8_t *future = nq_prime(list, nq_prefetch);
    for(const uint8_t *e=list;;) {
        uint64_t v; memcpy(&v,e,8); unsigned k=ctl_kind(v);
        if(k==CTL_LINK) { e=ctl_addr(v); future=nq_prime(e, nq_prefetch); continue; }
        if(!ctl_is_chunk(k)) die("NVN command list %p: corrupt control entry %#llx at %p",(const void *)list,(unsigned long long)v,(const void *)e);
        if (future) future = nq_hint_piece(future);
        e += 8;
        const uint8_t *p=ctl_addr(v),*pe=p+ctl_chunk_bytes(v);
        // A later recording in the same submission can reuse a layout even
        // when the first one did not. Restart with no remembered state.
        if (pause && !--pause) {
            layout = 1;
            misses = 0;
            sizes[0] = sizes[1] = 0;
        }
        const uint8_t *start = p;
        while(p<pe) { op_hdr h; memcpy(&h,p,8);
            if(h.size<8 || h.size&7 || h.size>(size_t)(pe-p)) die("NVN command list %p: record {op %u, size %u} at %p, %zu bytes into its piece of %zu at %p",(const void *)list,h.op,h.size,(const void *)p,(size_t)(p-ctl_addr(v)),ctl_chunk_bytes(v),(const void *)ctl_addr(v));
            // Common vertex layout pair. The two remembered records are
            // independently validated and need not be adjacent in memory.
            // Compare both headers and both payloads before skipping either.
            if (layout && h.op == OP_BIND_VATTR && sizes[0] == 80 &&
                sizes[1] == 144 && (size_t)(pe - p) >= 224 &&
                (nq_layout_equal(last[0], p, 80) & nq_layout_equal(last[1], p + 80, 144))) {
                if (p != start) nq_span(j, start, (size_t)(p - start));
                p += 224;
                start = p;
                elided += 2;
                saved += 224;
                misses = 0;
                // The following single-buffer bind and indexed draw have
                // only no-op address visitors. Keep their full bytes in the
                // open span and never read across a piece boundary.
                if ((size_t)(pe - p) >= 64) {
                    op_hdr vbuf, draw;
                    memcpy(&vbuf, p, 8);
                    memcpy(&draw, p + 24, 8);
                    if (vbuf.op == OP_BIND_VBUF1 && vbuf.size == 24 &&
                        draw.op == OP_DRAW_IDX && (draw.size == 40 || draw.size == 72) &&
                        draw.size <= (size_t)(pe - p) - 24)
                        p += 24 + draw.size;
                }
                continue;
            }
            if (layout && (h.op == OP_BIND_VATTR || h.op == OP_BIND_VSTREAM)) {
                unsigned slot = h.op == OP_BIND_VSTREAM;
                if (sizes[slot] == h.size && nq_layout_equal(last[slot], p, h.size)) {
                    if (p != start) nq_span(j, start, (size_t)(p - start));
                    p += h.size;
                    start = p;
                    elided++;
                    misses = 0;
                    saved += h.size;
                    // A repeated attribute/stream pair can be consumed together.
                    // Match the entire validated companion, including its opcode
                    // and length, without looking past the current piece.
                    unsigned other = slot ^ 1;
                    if (sizes[other] && (size_t)(pe - p) >= sizes[other] &&
                        nq_layout_equal(last[other], p, sizes[other])) {
                        p += sizes[other];
                        start = p;
                        elided++;
                        saved += sizes[other];
                    }
                    continue;
                }
                last[slot] = p;
                sizes[slot] = h.size;
                // Bound comparisons in stretches of constantly changing layouts.
                if (layout == 1 && ++misses == 64) { layout = 0; pause = 256; pauses++; }
            }
            // Keep packet hints adjacent to their original commands. Compact
            // records can expand to layout writes. Cuts start a fresh node.
            if (layout && h.op == OP_NATIVE_HINT) sizes[0] = sizes[1] = 0;
            if (!spans || !nq_plain(h)) {
                sizes[0] = sizes[1] = 0;
                if (spans && p != start) nq_span(j, start, (size_t)(p - start));
                nq_record(j,p,h);
                start = p + h.size;
            }
            p += h.size;
        }
        if (spans && start != pe) nq_span(j, start, (size_t)(pe - start));
        if(v&CTL_LAST) break;
        if (stream && stream->eligible && j->last && j->last->kind == NQ_COMMANDS &&
            j->last->length >= ((nq_stream == 2 ? 128u : 256u) << 10))
            j = nq_stream_start(stream, j);
        else if (stream && stream->send_middle)
            nq_stream_middle(stream);
    }
    if (nq_layout && nq_stats && j->frame % 300 == 0 && (elided || sizes[0] || sizes[1] || pauses))
        LOG("[nvn] queue layout frame %llu: omitted %u repeated writes, %u bytes, pauses %u", (unsigned long long)j->frame, elided, saved, pauses);
}
static void nq_flatten(nq_job *j, const uint8_t *list) { nq_flatten_pieces(j, list, NULL); }
static void nq_enqueue(nq_queue *q,nq_job *j) {
    if(q->last) q->last->next=j; else q->first=j; q->last=j; nq_put(q->tail); q->tail=j->receipt; q->tail->refs++; pthread_cond_broadcast(&nq_cv);
#ifdef SEQ_ACTIVE
    if(SEQ_ACTIVE()) {
        unsigned nodes=0, commands=0; size_t bytes=0;
        for(nq_node *n=j->first;n;n=n->next) { nodes++; commands+=n->kind==NQ_COMMANDS; bytes+=n->length; }
        SEQ("enqueue queue %llu job %llu frame %llu receipt %p nodes %u commands %u bytes %zu", (unsigned long long)q->serial,
            (unsigned long long)j->id, (unsigned long long)j->frame, (void *)j->receipt, nodes, commands, bytes);
    }
#endif
}
void nvn_queue_submit(queue_t *q,int count,const uint64_t *handles) {
    pthread_once(&nq_once,nq_start); nq_job *j=calloc(1,sizeof *j); if(!j) die("queue job allocation failed"); j->receipt=nq_new();
    j->objects.klen=16; j->frame=dm_nvn_frame_count();
#ifdef SEQ
    SEQ("submit enter queue %llu frame %llu receipt %p handles %d", (unsigned long long)q->serial, (unsigned long long)j->frame, (void *)j->receipt, count);
#endif
    pthread_once(&nq_spare_once, nq_spare_init);
    nq_stream_state stream = {0};
    uint64_t start_ns = nq_stats ? now_ns() : 0;
    // No scheduler lock while copying descriptors or resolving shader libraries.
#ifdef __ANDROID__
    int fast_sub = nq_enq_fast() >= 2;
    if (!fast_sub) dm_host_mutex_lock(&g_sub_mu);
    void *pool=nq_pool_push(); if (!fast_sub) { dm_host_work++; mtl_prepare(); dm_host_work--; } nq_cost cost=nq_cost_begin();
    nq_id_assign(j);
    if (fast_sub && nq_stream && count == 1) {
        stream.eligible = 1;
        stream.queue = q;
        nq_flatten_pieces(j, (const uint8_t *)(uintptr_t)handles[0], &stream);
        if (stream.job) j = &stream.suffix;
    } else {
        for (int i = 0; i < count; ++i) nq_flatten(j, (const uint8_t *)(uintptr_t)handles[i]);
    }
    nq_end(j);
    nq_cost_end(cost); nq_pool_pop(pool); if (!fast_sub) pthread_mutex_unlock(&g_sub_mu);
#else
    dm_host_mutex_lock(&g_sub_mu); void *pool=nq_pool_push(); dm_host_work++; mtl_prepare(); dm_host_work--; nq_cost cost=nq_cost_begin();
    for(int i=0;i<count;i++) nq_flatten(j,(const uint8_t *)(uintptr_t)handles[i]); nq_end(j);
    nq_cost_end(cost); nq_pool_pop(pool); pthread_mutex_unlock(&g_sub_mu);
#endif
    if (nq_stats) {
        static _Thread_local uint64_t ns, bytes, count;
        size_t size = stream.prefix_bytes;
        for (nq_node *node = j->first; node; node = node->next) size += node->length;
        if (size >= NQ_REUSE_MIN) {
            ns += now_ns() - start_ns;
            bytes += size;
            if (++count == 300) {
                LOG("[nvn] queue copy frame %llu: 300 large jobs, %.3f ms and %.0f bytes per job, reuse %d spans %d",
                    (unsigned long long)j->frame, ns / 3e8, bytes / 300.0, nq_spare_on, nq_spans);
                ns = bytes = count = 0;
            }
        }
    }
    int waits=0; for(nq_node *node=j->first;node;node=node->next) waits|=node->kind==NQ_EVENT || node->kind==NQ_SYNC;
    nvn_cap_queue(q->serial,waits);
    if (stream.job) { nq_stream_finish(&stream); return; }
    pthread_mutex_lock(&nq_mu);
    nq_resolve_syncs(j);
    nq_enqueue(nq_get(q),j); pthread_mutex_unlock(&nq_mu);
}
// The window retains this logical receipt until it reacquires or finalizes that image.
// Only replay turns it into a physical display ticket; present never waits on the guest thread.
uint64_t nvn_queue_present(queue_t *q,const tex_t *t,double period,const int crop[4]) {
    nvn_cap_queue(q->serial,0);
    pthread_once(&nq_once,nq_start); nq_job *j=calloc(1,sizeof *j); if(!j) die("queue present allocation failed");
    j->receipt=nq_new(); j->frame=dm_nvn_frame_count(); nq_node *n=nq_append(j,NQ_PRESENT);
#ifdef __ANDROID__
    int fast_pres = nq_enq_fast() >= 1;
    if (!fast_pres) dm_host_mutex_lock(&g_sub_mu);
    nq_id_assign(j);
    nq_tex_snapshot(&n->texture,t);
    if (!fast_pres) pthread_mutex_unlock(&g_sub_mu);
#else
    nq_tex_snapshot(&n->texture,t);
#endif
    n->period=period; if(crop) memcpy(n->crop,crop,sizeof n->crop);
    pthread_mutex_lock(&nq_mu); j->receipt->refs++; uint64_t ticket=(uintptr_t)j->receipt;
    nq_enqueue(nq_get(q),j); pthread_mutex_unlock(&nq_mu); return ticket;
}
void nvn_queue_test_hold(int on) { pthread_mutex_lock(&nq_mu); nq_test_held=on; pthread_cond_broadcast(&nq_cv); pthread_mutex_unlock(&nq_mu); }
void nvn_queue_present_release(uint64_t ticket) {
    if(!nvn_logical_queues_on() || !ticket) return; pthread_mutex_lock(&nq_mu); nq_put((nq_receipt *)(uintptr_t)ticket); pthread_mutex_unlock(&nq_mu);
}
uint64_t nvn_queue_present_wait(uint64_t ticket) {
    if(!ticket) return 0; nq_receipt *r=(nq_receipt *)(uintptr_t)ticket;
    // The window owns the receipt through this call. Capture its published fence
    // before releasing it: a later queue submission must not retarget this image.
    pthread_mutex_lock(&nq_mu); while(!r->published) pthread_cond_wait(&nq_cv,&nq_mu); uint64_t physical=r->present, fence=r->fence; pthread_mutex_unlock(&nq_mu);
    if(physical) mtl_present_wait(physical);
    return fence;
}
void nvn_queue_fence(queue_t *q,sync_t *s) {
    pthread_mutex_lock(&nq_mu); nq_queue *p=nq_get(q);
    if(p->tail) nq_set_sync(s,p->tail); else { if(s->fenced==3) nq_put((nq_receipt *)(uintptr_t)s->fence); s->fenced=1; s->fence=p->physical; }
    pthread_mutex_unlock(&nq_mu);
}
int nvn_sync_wait(const sync_t *s,uint64_t timeout) {
    uint64_t start=now_ns(),fence=0; pthread_mutex_lock(&nq_mu);
#ifdef SEQ
    uint64_t receipt=s->fenced==3?s->fence:0;
    unsigned was_published=s->fenced==3?((nq_receipt *)(uintptr_t)s->fence)->published:1;
#endif
    while(!nq_sync_encoded(s,&fence)) {
        uint64_t elapsed=now_ns()-start; if(timeout!=UINT64_MAX && elapsed>=timeout) { pthread_mutex_unlock(&nq_mu); return 0; }
        if(timeout==UINT64_MAX) pthread_cond_wait(&nq_cv,&nq_mu);
        else { uint64_t left=timeout-elapsed; struct timespec ts={(time_t)(left/1000000000ull),(long)(left%1000000000ull)}; pthread_cond_timedwait_relative_np(&nq_cv,&nq_mu,&ts); }
    }
    pthread_mutex_unlock(&nq_mu); uint64_t elapsed=now_ns()-start;
    int ok=mtl_wait(fence,timeout==UINT64_MAX?timeout:elapsed>=timeout?0:timeout-elapsed);
#ifdef SEQ
    if(timeout) SEQ("logical wait receipt %p published-at-entry %u GPU fence %llu publication %.3f ms GPU %.3f ms -> %d",
        (void *)(uintptr_t)receipt, was_published, (unsigned long long)fence, elapsed / 1e6, (now_ns()-start-elapsed) / 1e6, ok);
#endif
    return ok;
}
void nvn_queue_wait_sync(queue_t *q,const sync_t *s) {
    nvn_cap_queue(q->serial,1);
    pthread_once(&nq_once,nq_start); nq_job *j=calloc(1,sizeof *j); if(!j) die("queue wait allocation failed"); j->receipt=nq_new();
    pthread_mutex_lock(&nq_mu); nq_snapshot_sync(nq_append(j,NQ_SYNC),s); nq_enqueue(nq_get(q),j); pthread_mutex_unlock(&nq_mu);
}
void nvn_queue_finish(queue_t *q) { sync_t s={0}; nvn_queue_fence(q,&s); nvn_sync_wait(&s,UINT64_MAX); nvn_sync_release(&s);
    pthread_mutex_lock(&nq_mu); uint64_t present=nq_get(q)->present; pthread_mutex_unlock(&nq_mu);
    if(present) mtl_present_wait(present);
}
void nvn_queue_forget(queue_t *q) { if (!nvn_logical_queues_on()) return; nvn_queue_finish(q); pthread_mutex_lock(&nq_mu); nq_queue **p=&nq_queues; while(*p && (*p)->serial!=q->serial) p=&(*p)->next; if(*p) { nq_queue *old=*p; *p=old->next; nq_put(old->tail); free(old); } pthread_mutex_unlock(&nq_mu); }
