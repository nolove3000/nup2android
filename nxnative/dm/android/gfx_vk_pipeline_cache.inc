#include <sys/resource.h>
// Writable driver products are separate from portable shader assets. Validate
// our envelope and Vulkan's version-one header before handing bytes to a driver.
// https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineCacheHeaderVersionOne.html
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <errno.h>
#include <stddef.h>
#include <fcntl.h>
#include <time.h>
#include <sys/mman.h>
#include <unistd.h>
// Memory (2026-11-27): Ocarina of Time's whole warm-up cache is ~937 MB, and Android's low-memory killer took the game during its load. The file was read into a
// malloc'd copy beside the driver's own (two copies at the start), each save serialized it into another malloc'd copy, and a compaction made a second driver cache
// from that for 20 s (three). Now the file is mapped for the driver's import and unmapped after it; a save serializes straight into its mapped staging file (no
// anonymous copy; DM_VK_PCACHE_SAVE_MMAP=0: a buffer, as before); a cache over DM_VK_PCACHE_COMPACT_MAX_MB (default 256) is not compacted (the map-count problem
// compaction solves comes from many pipelines added in one session, not from a large loaded cache); and the timer's and the bursts' saves wait until the prewarm
// is done and DM_VK_PCACHE_SAVE_DELAY_S (default 90) after the load (the warm-up's and the exit's saves do not). The process's VmRSS / VmHWM / VmSwap are logged at each step
static void pcache_rss(const char *at) {
    FILE *f=fopen("/proc/self/status","r"); if (!f) return; char l[160]; long rss=-1,hwm=-1,sw=-1;
    while (fgets(l,sizeof l,f)) { if (!strncmp(l,"VmRSS:",6)) rss=atol(l+6); else if (!strncmp(l,"VmHWM:",6)) hwm=atol(l+6); else if (!strncmp(l,"VmSwap:",7)) sw=atol(l+7); }
    fclose(f); VKLOG("vk: pipeline cache memory %s: VmRSS %ld MB, VmHWM %ld MB, VmSwap %ld MB",at,rss>>10,hwm>>10,sw>>10);
}
static int64_t g_pcache_loaded_ns;

enum { PCACHE_ABI=1 };
// The largest cache saved or loaded. It was a fixed 256 MB, and a save over it was left out with no word: Ocarina of Time's warm-up (38,684 parts on U13) filled 263 MB,
// so from then on no session kept the parts it compiled (the variants the warm-up does not make), and every start compiled them again, 1,600 a session at 80-130 ms each,
// some of them on the replay thread at first sight (the first camera turn toward a part of a scene). DM_VK_PCACHE_MAX_MB (start-up; default 2048: the whole warm-up came to 934 MB once nothing cut it off)
static size_t g_pcache_max=(size_t)2048<<20;
static void pcache_max_init(void) { const char *e=getenv("DM_VK_PCACHE_MAX_MB"); if (e && atol(e)>0) g_pcache_max=(size_t)atol(e)<<20; }
static uint64_t pcache_tick(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (uint64_t)t.tv_sec*1000000000ull+(uint64_t)t.tv_nsec; }
#define PCACHE_MAX_BYTES g_pcache_max
typedef struct {
    char magic[8];
    uint32_t schema,abi,vendor,device,driver,api;
    uint8_t uuid[VK_UUID_SIZE],device_uuid[VK_UUID_SIZE],driver_uuid[VK_UUID_SIZE];
    char chain[16];
    uint64_t bytes;
    uint8_t digest[32];
} pcache_header;
_Static_assert(sizeof(pcache_header)==136,"pipeline cache envelope layout changed");
static VkPhysicalDeviceIDProperties g_pcache_ids={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
static char g_pcache_path[1024];
static _Atomic uint64_t g_pcache_generation;
static uint64_t g_pcache_saved;
static size_t g_pcache_bytes;
static uint8_t g_pcache_digest[32];
static int g_pcache_digest_valid,g_pcache_migrate;
static pthread_mutex_t g_pcache_io=PTHREAD_MUTEX_INITIALIZER;
// Saved also after a burst of new pipelines, besides gfx_vk_present.c's timer (every 1800 presents: 60-90 s at Ocarina of Time's 20-30 fps, where the first scene
// builds most of its pipelines): once PCACHE_BURST more have been made since the last save began and PCACHE_GAP_NS have passed since it, a save runs on a thread of
// its own (vk_pipeline_cache_changed, which each pipeline built calls), so a force-kill soon after a scene's first load keeps them. The rule is droidplay-core c3c723280's
enum { PCACHE_BURST=64 };
static int64_t g_pcache_gap_ns=15000000000ll;   // PCACHE_GAP_NS (a variable: the unit test shortens it)
static _Atomic uint64_t g_pcache_kick_gen;      // the generation the last save began at
static _Atomic int64_t g_pcache_kick_ns;        // and when (CLOCK_MONOTONIC; 0: none yet)
static int64_t pcache_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (int64_t)t.tv_sec*1000000000ll+t.tv_nsec; }
void vk_pipeline_cache_save(void);
void vk_pipeline_cache_save_soon(void);
static void *pcache_save_main(void *unused) { (void)unused; vk_pipeline_cache_save_soon(); return NULL; }
static void pcache_burst(uint64_t generation) {
    uint64_t base=atomic_load_explicit(&g_pcache_kick_gen,memory_order_relaxed);
    if (generation<base+PCACHE_BURST || !V.pcache || !g_pcache_path[0]) return;
    int64_t now=pcache_now(),last=atomic_load_explicit(&g_pcache_kick_ns,memory_order_relaxed);
    if (last && now-last<g_pcache_gap_ns) return;
    if (!atomic_compare_exchange_strong(&g_pcache_kick_gen,&base,generation)) return;   // one builder starts it
    atomic_store_explicit(&g_pcache_kick_ns,now,memory_order_relaxed);
    pthread_t th; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a,PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th,&a,pcache_save_main,NULL)) VKLOG("vk: pipeline-cache save after %d new pipelines: no thread",PCACHE_BURST);
    pthread_attr_destroy(&a);
}

static pcache_header pcache_identity(void) {
    pcache_header h={.magic="DMVKPC1",.schema=1,.abi=PCACHE_ABI,.vendor=V.props.vendorID,
        .device=V.props.deviceID,.driver=V.props.driverVersion,.api=V.props.apiVersion};
    memcpy(h.uuid,V.props.pipelineCacheUUID,sizeof h.uuid);
    memcpy(h.device_uuid,g_pcache_ids.deviceUUID,sizeof h.device_uuid);
    memcpy(h.driver_uuid,g_pcache_ids.driverUUID,sizeof h.driver_uuid);
    snprintf(h.chain,sizeof h.chain,"%s",vk_fp_host() ? "nx2android-fp0" : "nx2android");   // compiled with FPCR 0 (gfx_vk_core.c fp_enter): not the flush-to-zero builds of before
    return h;
}
static uint32_t pcache_u32(const uint8_t *p) {
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}
static int pcache_driver_header(const void *data,size_t bytes) {
    const uint8_t *p=data;
    return bytes>=32 && pcache_u32(p)==32 && pcache_u32(p+4)==VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
        pcache_u32(p+8)==V.props.vendorID && pcache_u32(p+12)==V.props.deviceID && !memcmp(p+16,V.props.pipelineCacheUUID,VK_UUID_SIZE);
}
static void pcache_path(void) {
    const char *root=getenv("DM_ROOT");g_pcache_path[0]=0;
    if (!root || !*root) return;
    int n=snprintf(g_pcache_path,sizeof g_pcache_path,"%s/vk_pipeline_cache.bin",root);
    if (n<0 || (size_t)n>=sizeof g_pcache_path) g_pcache_path[0]=0;
}
static void pcu_install(void);
static size_t pcache_load(void) {
    pcu_install(); pcache_max_init();
    VkPhysicalDeviceProperties2 props={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&g_pcache_ids};
    vkGetPhysicalDeviceProperties2(V.pd,&props);
    pcache_path();pcache_header identity=pcache_identity(),header;size_t bytes=0;void *data=NULL,*map=NULL;size_t map_len=0;
    int legacy=0;uint8_t digest[32];
    g_pcache_digest_valid=0;g_pcache_migrate=0;
    FILE *file=g_pcache_path[0] && !getenv("DM_VK_NOPCACHE") ? fopen(g_pcache_path,"rb") : NULL;
    if (file) {
        struct stat st;uint8_t prefix[32];size_t payload=0;
        int valid=!fstat(fileno(file),&st) && S_ISREG(st.st_mode) &&
            st.st_size>=32 && (uint64_t)st.st_size<=sizeof header+PCACHE_MAX_BYTES &&
            fread(prefix,1,sizeof prefix,file)==sizeof prefix;
        if (valid && !memcmp(prefix,identity.magic,sizeof identity.magic)) {
            rewind(file);
            if (fread(&header,1,sizeof header,file)==sizeof header &&
                !memcmp(&header,&identity,offsetof(pcache_header,bytes)) &&
                header.bytes>=32 && header.bytes<=PCACHE_MAX_BYTES &&
                (uint64_t)st.st_size==sizeof header+header.bytes) payload=header.bytes;
        } else if (valid && st.st_size<=PCACHE_MAX_BYTES && pcache_driver_header(prefix,sizeof prefix)) {
            // Pre-envelope files carry only Vulkan's device/UUID header. Preserve
            // that compatibility check, then upgrade on the next successful save.
            legacy=1;payload=(size_t)st.st_size;rewind(file);
        }
        if (payload) {
            pcache_rss("before the load");
            size_t off=legacy ? 0 : sizeof header; void *m=mmap(NULL,(size_t)st.st_size,PROT_READ,MAP_PRIVATE,fileno(file),0);
            if (m!=MAP_FAILED) { madvise(m,(size_t)st.st_size,MADV_SEQUENTIAL); map=m; map_len=(size_t)st.st_size; data=(uint8_t *)m+off; }
            else { data=malloc(payload); if (data && (fseek(file,(long)off,SEEK_SET) || fread(data,1,payload,file)!=payload)) { free(data); data=NULL; } }
            if (data && pcache_driver_header(data,payload)) {
                CC_SHA256(data,(CC_LONG)payload,digest);
                if (legacy || !memcmp(digest,header.digest,sizeof digest)) bytes=payload;
            }
        }
        fclose(file);
        if (!bytes) { if (map) munmap(map,map_len); else free(data); data=NULL; map=NULL; VKLOG("vk: ignored incompatible or corrupt pipeline cache"); }
    }
    VkPipelineCacheCreateInfo info={VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,NULL,0,bytes,data};
    VkResult result=vkCreatePipelineCache(V.dev,&info,NULL,&V.pcache);
    if (result!=VK_SUCCESS) {
        V.pcache=VK_NULL_HANDLE;
        if (bytes) {
            info.initialDataSize=0;info.pInitialData=NULL;
            VKLOG("vk: driver rejected saved pipeline cache (%d); creating an empty cache",result);
            result=vkCreatePipelineCache(V.dev,&info,NULL,&V.pcache);
            if (result!=VK_SUCCESS) V.pcache=VK_NULL_HANDLE;
        }
        if (result!=VK_SUCCESS) LOG("[RED] [vk] could not create an empty pipeline cache (%d)",result);
        bytes=0;
    }
    if (bytes) {
        memcpy(g_pcache_digest,digest,sizeof digest);g_pcache_bytes=bytes;g_pcache_digest_valid=1;g_pcache_migrate=legacy;
    }
    if (bytes) VKLOG("vk: loaded %zu pipeline-cache bytes for this device, driver and shader chain%s",bytes,map ? " (mapped)" : "");
    if (bytes) pcache_rss("with the driver's copy made");
    if (map) munmap(map,map_len); else free(data);
    if (bytes) pcache_rss("after the load");
    g_pcache_loaded_ns=pcache_now(); return bytes;
}
void vk_pipeline_cache_changed(void) { pcache_burst(atomic_fetch_add_explicit(&g_pcache_generation,1,memory_order_relaxed)+1); }
// Compaction (Turnip): a pipeline cache that pipelines were added to keeps each added shader as an allocation of its own, about 32 KB, each its own mapping; Mario
// Odyssey's ~4,500 pipelines built again after a driver change reached vm.max_map_count (65,530) and allocations failed. A cache made from saved data holds them in
// one block (the next start had ~6,600 mappings). So each save after PCACHE_COMPACT more pipelines also makes a new cache from the data just saved and takes it in
// place of the old one, which goes PCACHE_RETIRE_S later (builds that began with it are done by then; what they add to it after the snapshot is made again later).
// DM_VK_PCACHE_COMPACT=<pipelines> (start-up; 0 off): default 1000 with pipeline libraries (Turnip), else off
enum { PCACHE_RETIRE_S=20 };
static uint64_t g_pcache_compacted;
// The old cache goes PCACHE_RETIRE_S after the swap and once no build uses it: a build reads V.pcache at its start, and one that took longer than PCACHE_RETIRE_S (a slow
// compile on Tomodachi Life) crashed in the driver's cache lookup (vk_pipeline_cache_lookup_object -> set_rehash) after the cache went under it. Every pipeline creation
// goes through pcu_enter / pcu_leave (the vkCreateGraphicsPipelines / vkCreateComputePipelines entry points are wrapped at pcache_load), which count the builds in
// flight on each cache; the retire thread only marks the cache expired while that count is above 0, and the last build to leave destroys it
enum { PCU_N=8 };
static struct { VkPipelineCache c; int users, expired; } g_pcu[PCU_N];
static pthread_mutex_t g_pcu_mu=PTHREAD_MUTEX_INITIALIZER;
static PFN_vkCreateGraphicsPipelines r_pcu_cgp; static PFN_vkCreateComputePipelines r_pcu_ccp;
static int pcu_enter(VkPipelineCache c) {   // → the slot to leave, -1: not counted (no cache, or every slot taken: as before, the timer alone)
    if (!c) return -1;
    pthread_mutex_lock(&g_pcu_mu); int i=0, f=-1;
    for (; i<PCU_N && g_pcu[i].c!=c; i++) if (f<0 && !g_pcu[i].c) f=i;
    if (i==PCU_N) i=f;
    if (i>=0) { g_pcu[i].c=c; g_pcu[i].users++; }
    pthread_mutex_unlock(&g_pcu_mu); return i;
}
static void pcu_leave(int i) {
    if (i<0) return;
    VkPipelineCache d=VK_NULL_HANDLE; pthread_mutex_lock(&g_pcu_mu);
    if (!--g_pcu[i].users && g_pcu[i].expired) { d=g_pcu[i].c; g_pcu[i].c=VK_NULL_HANDLE; g_pcu[i].expired=0; }
    pthread_mutex_unlock(&g_pcu_mu);
    if (d) { vkDestroyPipelineCache(V.dev,d,NULL); VKLOG("vk: the old pipeline cache went when its last build was done"); }
}
static VKAPI_ATTR VkResult VKAPI_CALL pcu_cgp(VkDevice d, VkPipelineCache c, uint32_t n, const VkGraphicsPipelineCreateInfo *ci, const VkAllocationCallbacks *a, VkPipeline *p) {
    int i=pcu_enter(c); VkResult r=r_pcu_cgp(d,c,n,ci,a,p); pcu_leave(i); return r; }
static VKAPI_ATTR VkResult VKAPI_CALL pcu_ccp(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo *ci, const VkAllocationCallbacks *a, VkPipeline *p) {
    int i=pcu_enter(c); VkResult r=r_pcu_ccp(d,c,n,ci,a,p); pcu_leave(i); return r; }
static void pcu_install(void) {
    if (r_pcu_cgp || !vkCreateGraphicsPipelines || !vkCreateComputePipelines) return;
    r_pcu_cgp=vkCreateGraphicsPipelines; vkCreateGraphicsPipelines=pcu_cgp; r_pcu_ccp=vkCreateComputePipelines; vkCreateComputePipelines=pcu_ccp;
}
static void *pcache_retire_main(void *c) {
    sleep(PCACHE_RETIRE_S);
    VkPipelineCache old=(VkPipelineCache)c; int busy=0; pthread_mutex_lock(&g_pcu_mu);
    for (int i=0; i<PCU_N; i++) if (g_pcu[i].c==old) { if (g_pcu[i].users) { g_pcu[i].expired=1; busy=g_pcu[i].users; } else g_pcu[i].c=VK_NULL_HANDLE; }
    pthread_mutex_unlock(&g_pcu_mu);
    if (busy) VKLOG("vk: the old pipeline cache stays until its %d build(s) in flight are done", busy);
    else vkDestroyPipelineCache(V.dev,old,NULL);
    return NULL;
}
static void pcache_compact(const void *data,size_t bytes,uint64_t generation) {
    static long every=-1; if (every<0) { const char *e=getenv("DM_VK_PCACHE_COMPACT"); every=e ? atol(e) : V.has_gpl ? 1000 : 0; }
    if (every<=0 || generation<g_pcache_compacted+(uint64_t)every) return;
    static long maxmb=-1; if (maxmb<0) { const char *e=getenv("DM_VK_PCACHE_COMPACT_MAX_MB"); maxmb=e ? atol(e) : 256; }
    if (maxmb>0 && bytes>(size_t)maxmb<<20) { static int said; if (!said++) VKLOG("vk: pipeline cache of %zu MB not compacted (over DM_VK_PCACHE_COMPACT_MAX_MB %ld: a second driver copy for 20 s)",bytes>>20,maxmb); g_pcache_compacted=generation; return; }
    VkPipelineCacheCreateInfo info={VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,NULL,0,bytes,data};VkPipelineCache fresh;
    if (vkCreatePipelineCache(V.dev,&info,NULL,&fresh)!=VK_SUCCESS) return;
    VkPipelineCache old=V.pcache; __atomic_store_n(&V.pcache,fresh,__ATOMIC_RELEASE); g_pcache_compacted=generation;
    pthread_t th; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a,PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th,&a,pcache_retire_main,(void *)old)) VKLOG("vk: pipeline cache compacted, the old one is kept (no thread)");
    pthread_attr_destroy(&a);
    VKLOG("vk: pipeline cache compacted after %llu pipelines (%zu KB from saved data; the old cache goes in %d s)",(unsigned long long)generation,bytes>>10,PCACHE_RETIRE_S);
}
void vk_pipeline_cache_save(void) {
    if (!V.pcache || !g_pcache_path[0]) return;
    pthread_mutex_lock(&g_pcache_io);
    uint64_t generation=atomic_load_explicit(&g_pcache_generation,memory_order_relaxed);
    if (generation==g_pcache_saved && !g_pcache_migrate) { pthread_mutex_unlock(&g_pcache_io);return; }
    { uint64_t k=atomic_load_explicit(&g_pcache_kick_gen,memory_order_relaxed);   // (any save, the timer's too, starts the burst count and the gap again)
      while (k<generation && !atomic_compare_exchange_weak(&g_pcache_kick_gen,&k,generation)) {}
      atomic_store_explicit(&g_pcache_kick_ns,pcache_now(),memory_order_relaxed); }
    size_t bytes=0;void *data=NULL,*smap=NULL;size_t smap_len=0;int sfd=-1;char temporary[1100]={0};FILE *file=NULL;
    uint64_t t_size=pcache_tick(),t_data=0;
    if (vkGetPipelineCacheData(V.dev,V.pcache,&bytes,NULL)!=VK_SUCCESS || bytes<32) goto done;
    t_size=pcache_tick()-t_size;
    if (bytes>PCACHE_MAX_BYTES) { static size_t said; if (bytes>said+((size_t)64<<20)) { said=bytes; VKLOG("[RED] vk: pipeline cache %zu MB is over DM_VK_PCACHE_MAX_MB (%zu): not saved; what this session compiled is compiled again at the next start",bytes>>20,(size_t)(PCACHE_MAX_BYTES>>20)); } goto done; }
    size_t capacity=bytes;
    int length=snprintf(temporary,sizeof temporary,"%s.tmp",g_pcache_path);
    if (length<0 || (size_t)length>=sizeof temporary) { temporary[0]=0; goto done; }
    { const char *e=getenv("DM_VK_PCACHE_SAVE_MMAP"); if (!(e && *e=='0')) {   // straight into the staging file, mapped: no anonymous copy of the cache
        int fd=open(temporary,O_RDWR|O_CREAT|O_TRUNC|O_CLOEXEC|O_NOFOLLOW,0600);
        if (fd>=0 && !ftruncate(fd,(off_t)(sizeof(pcache_header)+capacity))) {
            void *m=mmap(NULL,sizeof(pcache_header)+capacity,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
            if (m!=MAP_FAILED) { smap=m; smap_len=sizeof(pcache_header)+capacity; sfd=fd; data=(uint8_t *)m+sizeof(pcache_header); }
            else { static int said; if (!said++) VKLOG("vk: pipeline-cache save: the staging file could not be mapped (%s): a buffer instead",strerror(errno)); }
        }
        if (!smap && fd>=0) close(fd); } }
    if (!data) { data=malloc(bytes); if (!data) goto done; }
    if (smap) pcache_rss("save: before the serialization");
    // DM_VK_PCACHE_PREFAULT (start-up, default on; 0 = as before): the staging file's pages are made before the driver's lock is taken. The serialization below holds the
    // driver's cache lock while it writes the whole cache (162 MB for Ocarina of Time), and into a fresh sparse file mapping every page was a fault that allocated the page
    // there: 100-112 ms under the lock (Odin 3, 2026-11-28), in which any pipeline made or looked up, the replay's too, waited. The same pages, made first, leave a copy
    { static int pf=-1; if (pf<0) { const char *e=getenv("DM_VK_PCACHE_PREFAULT"); pf=!(e && *e=='0'); }
      if (pf && smap) { uint64_t tp=pcache_tick(); int done_=0;
#ifdef MADV_POPULATE_WRITE
          done_=!madvise(smap,smap_len,MADV_POPULATE_WRITE);
#endif
          if (!done_) { volatile uint8_t *q=(volatile uint8_t *)smap; for (size_t o=0;o<smap_len;o+=4096) q[o]=0; }
          tp=pcache_tick()-tp; static int nsaid; if (nsaid++<4) VKLOG("vk: pipeline-cache save: %zu MB of the staging file made ahead in %.0f ms (%s; DM_VK_PCACHE_PREFAULT)",smap_len>>20,tp/1e6,done_ ? "MADV_POPULATE_WRITE" : "a write a page"); } }
    // A concurrent pipeline build can grow the cache between calls. A partial
    // snapshot is valid Vulkan data, but leave it dirty for the next save.
    t_data=pcache_tick();
    { VkResult gr=vkGetPipelineCacheData(V.dev,V.pcache,&bytes,data);
      if (gr!=VK_SUCCESS || bytes>capacity || !pcache_driver_header(data,bytes)) { static int nl; if (nl++<20) VKLOG("vk: pipeline-cache save not made: data %d, %zu of %zu bytes%s (left dirty for the next save)",gr,bytes,capacity,gr==VK_SUCCESS && bytes<=capacity ? ", bad header" : ""); goto done; } }
    t_data=pcache_tick()-t_data;
    // (both calls hold the driver's cache lock throughout: a pipeline looked up or made meanwhile, the replay's too, waits for them)
    { static int nsaid; if (t_size+t_data>30000000ull && nsaid++<16) VKLOG("vk: pipeline-cache save of %zu MB held the driver's cache %.0f + %.0f ms",bytes>>20,t_size/1e6,t_data/1e6); }
    pcache_header header=pcache_identity();header.bytes=bytes;CC_SHA256(data,(CC_LONG)bytes,header.digest);
    if (!g_pcache_migrate && g_pcache_digest_valid && bytes==g_pcache_bytes &&
        !memcmp(header.digest,g_pcache_digest,sizeof header.digest)) { g_pcache_saved=generation; { static int nl; if (nl++<20) VKLOG("vk: pipeline-cache save: the same %zu bytes as the saved file (generation %llu): not written",bytes,(unsigned long long)generation); } goto done; }
    // One process owns DM_ROOT; the I/O lock serializes saves. Reuse the same
    // staging name so an interrupted write cannot accumulate cache-sized files.
    int ok;
    if (smap) {   // the header in front, the file cut to the bytes written (a concurrent build may have left the snapshot shorter than the size asked)
        memcpy(smap,&header,sizeof header);
        ok=!msync(smap,sizeof header+bytes,MS_SYNC); munmap(smap,smap_len); smap=NULL; data=NULL;
        if (ok) ok=!ftruncate(sfd,(off_t)(sizeof header+bytes)) && !fsync(sfd);
        if (close(sfd)) ok=0; sfd=-1;
        if (ok) pcache_rss("save: written");
    } else {
        int fd=open(temporary,O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC|O_NOFOLLOW,0600);if (fd<0) goto done;
        file=fdopen(fd,"wb");if (!file) { close(fd);goto done; }
        ok=fwrite(&header,1,sizeof header,file)==sizeof header && fwrite(data,1,bytes,file)==bytes;
        if (ok) ok=fflush(file)==0 && fsync(fileno(file))==0;
        if (fclose(file)) ok=0;
        file=NULL;
    }
    if (ok && !rename(temporary,g_pcache_path)) {
        temporary[0]=0;g_pcache_saved=generation;g_pcache_bytes=bytes;
        memcpy(g_pcache_digest,header.digest,sizeof header.digest);g_pcache_digest_valid=1;g_pcache_migrate=0;
        if (data) pcache_compact(data,bytes,generation);
        else { int cfd=open(g_pcache_path,O_RDONLY|O_CLOEXEC); void *cm=cfd>=0 ? mmap(NULL,sizeof header+bytes,PROT_READ,MAP_PRIVATE,cfd,0) : MAP_FAILED;   // (from the saved file, mapped)
               if (cm!=MAP_FAILED) { pcache_compact((uint8_t *)cm+sizeof header,bytes,generation); munmap(cm,sizeof header+bytes); } if (cfd>=0) close(cfd); }
    }
    else VKLOG("vk: pipeline-cache write was not published: %s",strerror(errno));
done:
    if (file) fclose(file);
    if (smap) { munmap(smap,smap_len); data=NULL; }
    if (sfd>=0) close(sfd);
    if (temporary[0]) unlink(temporary);
    free(data);pthread_mutex_unlock(&g_pcache_io);
}

// The timer's and the bursts' saves (not the warm-up's or the exit's): not while the start is still loading (the prewarm at work, or within
// DM_VK_PCACHE_SAVE_DELAY_S of the cache's load), so a save's serialization never adds to the load's memory peak
int vk_prewarm_busy(void);
// DM_VK_PCACHE_SAVE_RSS_MB (start-up, default 6450; 0 = no check): an in-play save (the timer's, a burst's, a missed pipeline's) is put off while the process's
// resident memory and the cache's size together are over it: the serialization makes the whole cache resident again (the staging file's pages, 170 MB for
// Ocarina of Time), on top of a village that already stands at 6.2-6.5 GB. Put-off saves are tried again; the exit's and the warm-up's are not checked
static int pcache_room(void) {
    static long lim=-1; if (lim<0) { const char *e=getenv("DM_VK_PCACHE_SAVE_RSS_MB"); lim=e ? atol(e) : 9000; }
    if (lim<=0) return 1;
    FILE *f=fopen("/proc/self/statm","r"); long pages=0,res=0; if (f) { if (fscanf(f,"%ld %ld",&pages,&res)!=2) res=0; fclose(f); }
    uint64_t rss=(uint64_t)res*(uint64_t)sysconf(_SC_PAGESIZE), need=g_pcache_bytes ? g_pcache_bytes+(16u<<20) : (192u<<20);
    if (rss+need<=(uint64_t)lim<<20) return 1;
    static int nl; if (nl++<20) VKLOG("vk: pipeline-cache save put off: %llu MB resident + %llu MB for the cache over DM_VK_PCACHE_SAVE_RSS_MB %ld",(unsigned long long)(rss>>20),(unsigned long long)(need>>20),lim);
    return 0;
}
// After a missed compute kernel or slow graphics compilation, a save soon: on its own thread, 3 s later (more misses meanwhile go
// with it), once the start's load is past (the same DM_VK_PCACHE_SAVE_DELAY_S rule as the timer's saves; waited for, at most 10 minutes), at nice 10. Before, a
// kernel missed in play reached the saved cache only with the next burst of 64 pipelines or the timer, and Ocarina of Time's sessions ended (force-stopped) with
// the save in the middle of its serialization: the same kernels were missed again at the next start (2026-11-30). The write itself is a temporary file renamed
// over the cache, so a kill during a save leaves the old one. DM_VK_PCACHE_MISS_SAVE=0 (start-up): no such save
static _Atomic int g_pcache_miss_pending;
static void *pcache_miss_main(void *unused) {
    (void)unused; pthread_setname_np(pthread_self(), "vk cache save"); setpriority(PRIO_PROCESS, 0, 10);
    static long delay=-1; if (delay<0) { const char *e=getenv("DM_VK_PCACHE_SAVE_DELAY_S"); delay=e ? atol(e) : 90; }
    sleep(3);
    for (int i=0;i<300 && (vk_prewarm_busy() || (g_pcache_loaded_ns && pcache_now()-g_pcache_loaded_ns<(int64_t)delay*1000000000ll));i++) sleep(2);
    for (int i=0;i<60 && !pcache_room();i++) sleep(10);   // (at most 10 minutes put off; then the timer's saves take it over)
    atomic_store(&g_pcache_miss_pending,0);
    if (!pcache_room()) return NULL;
    VKLOG("vk: pipeline-cache save after a pipeline the replay waited for (DM_VK_PCACHE_MISS_SAVE)");
    vk_pipeline_cache_save();
    return NULL;
}
void vk_pipeline_cache_save_after_miss(void) {
    // Replay and background graphics workers can arrive concurrently.
    const char *e=getenv("DM_VK_PCACHE_MISS_SAVE");
    int on=!(e && *e=='0');
    int z=0; if (!on || !V.pcache || !g_pcache_path[0] || !atomic_compare_exchange_strong(&g_pcache_miss_pending,&z,1)) return;
    pthread_t th; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at,PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th,&at,pcache_miss_main,NULL)) atomic_store(&g_pcache_miss_pending,0);
    pthread_attr_destroy(&at);
}
void vk_pipeline_cache_save_soon(void) {
    static long delay=-1; if (delay<0) { const char *e=getenv("DM_VK_PCACHE_SAVE_DELAY_S"); delay=e ? atol(e) : 90; }
    if (vk_prewarm_busy() || (g_pcache_loaded_ns && pcache_now()-g_pcache_loaded_ns<(int64_t)delay*1000000000ll)) return;
    if (!pcache_room()) return;
    vk_pipeline_cache_save();
}
