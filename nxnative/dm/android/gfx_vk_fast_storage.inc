// Refresh storage-dependent descriptors while every pipeline/render state is unchanged.
// Included after fd_same: callers must first pass its complete storage-only classification.
typedef struct {
    uint32_t dofs[3 * 96], stages, changed, hash_mask;
    uint64_t hash[3];
    int lo, hi;
} fd_storage_plan;
enum { FS_CANDIDATE, FS_READY, FS_TAKEN, FS_CHECKED, FS_BAD,
       FS_CONTEXT, FS_SHADER, FS_MEMO, FS_SET, FS_NUMERIC, FS_MOVED,
       FS_BIND, FS_ALIAS, FS_BIND_LEGACY, FS_COUNT };
static uint64_t g_fstorage_n[FS_COUNT];
// Direct replay owns its plain counters. Queued calls can execute on the recorder
// (or after a DQ drain), so their coverage is atomic. Count executed results only.
static uint64_t g_fstorage_offset_direct[2];
static _Atomic uint64_t g_fstorage_offset_n[2];
static int lane_quiet(void);
static void fd_storage_report(void) {
    static uint64_t next; static int mode = -1;
    if (g_tex_frame < next && mode == g_fast_storage) return;
    next = g_tex_frame + 600; mode = g_fast_storage;
    VKLOG("fast storage at present %llu mode %d: candidates %llu ready %llu taken %llu checked %llu differences %llu; refusals context %llu shader %llu memo %llu set %llu numeric %llu moved %llu; descriptor binds %llu equivalent set handles %llu",
        (unsigned long long)g_tex_frame, g_fast_storage,
        (unsigned long long)g_fstorage_n[FS_CANDIDATE], (unsigned long long)g_fstorage_n[FS_READY],
        (unsigned long long)g_fstorage_n[FS_TAKEN], (unsigned long long)g_fstorage_n[FS_CHECKED],
        (unsigned long long)g_fstorage_n[FS_BAD], (unsigned long long)g_fstorage_n[FS_CONTEXT],
        (unsigned long long)g_fstorage_n[FS_SHADER], (unsigned long long)g_fstorage_n[FS_MEMO],
        (unsigned long long)g_fstorage_n[FS_SET], (unsigned long long)g_fstorage_n[FS_NUMERIC],
        (unsigned long long)g_fstorage_n[FS_MOVED], (unsigned long long)g_fstorage_n[FS_BIND],
        (unsigned long long)g_fstorage_n[FS_ALIAS]);
    VKLOG("fast storage offset binds at present %llu: native %llu driver fallback %llu legacy requests %llu",
        (unsigned long long)g_tex_frame,
        (unsigned long long)(g_fstorage_offset_direct[1] + atomic_load_explicit(&g_fstorage_offset_n[1], memory_order_relaxed)),
        (unsigned long long)(g_fstorage_offset_direct[0] + atomic_load_explicit(&g_fstorage_offset_n[0], memory_order_relaxed)),
        (unsigned long long)g_fstorage_n[FS_BIND_LEGACY]);
}
static int fd_storage_refuse(int why) { g_fstorage_n[why]++; return 0; }
static int fd_storage_plan_make(fd_storage_plan *out) {
    g_fstorage_n[FS_CANDIDATE]++;
    // The active offset prefix is copied below. Only hash_mask entries
    // are read, and a refused plan never reaches the binder or verifier.
    out->stages = out->changed = out->hash_mask = 0; out->lo = out->hi = -1;
    if (!g_fast_storage || !g_fd.ok || !lane_quiet() || g_x_nosetmemo || g_x_setverify ||
        g_x_nosetc || g_x_nodrvc || g_x_nobc || !g_buffer_memo || g_var_now || vk_ubd_pending() ||
        g_fd.nsets < 1 || g_fd.nsets > VK_NSETS || g_fd.ndofs > 3 * 96 ||
        g_fd.epoch != g_set_epoch || g_fd.gen != g_cmd_gen || g_bc.gen != g_cmd_gen || g_bc_stale ||
        S.pass_open != 1 || g_fd.sub_pass != g_sub_pass || S.bound_pipe != g_fd.p ||
        g_bc.nsets != (uint32_t)g_fd.nsets || g_bc.ndofs != g_fd.ndofs ||
        memcmp(g_bc.sets + 1, g_fd.sets + 1, (size_t)(g_fd.nsets - 1) * sizeof g_fd.sets[0]) ||
        memcmp(g_bc.dofs, g_fd.dall, (size_t)g_fd.ndofs * sizeof(uint32_t)) ||
        g_fd.pool != vk_pool_gen() || g_fd.tex != g_tex_gen ||
        g_fd.samp != __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE))
        return fd_storage_refuse(FS_CONTEXT);
    // CPU uniform handle tables and per-draw claim/image work need canonical
    // preparation. Pool-only shared table sets (g_fd.tbl with !g_fd.handle_table)
    // stay immutable across storage-only refreshes once fd_table_reuse_reason() is OK.
    if (g_fd.tbl && (g_fd.handle_table || fd_table_reuse_reason() != TFR_OK))
        return fd_storage_refuse(FS_SHADER);
    memcpy(out->dofs, g_fd.dall, (size_t)g_fd.ndofs * sizeof(uint32_t));
    for (int st = 0; st < 3; st++) {
        vkshader_t *s = S.sh[st];
        int changed = g_fd.stage_gen[st] != g_ssbo_gen[st] &&
                      memcmp(S.ssbo[st], g_fd.ssbo[st], sizeof g_fd.ssbo[st]) != 0;
        if (changed) out->changed |= 1u << st;
        if (!s) continue;
        if (s->storage_images != 2 || s->gs_claim_invocations || s->ntbl || !fd_shader(s))
            return fd_storage_refuse(FS_SHADER);
        int refresh = changed && fd_reads_ssbo(s);
        int check_dyn = s->ndyn > 0;
        if (!refresh && !check_dyn && g_fast_storage != 2) continue;
        if (s->set < 1 || s->set >= g_fd.nsets || s->ndyn > 96 ||
            g_fd.at[s->set] > g_fd.ndofs || s->ndyn > g_fd.ndofs - g_fd.at[s->set] ||
            g_fd.at[s->set + 1] - g_fd.at[s->set] != s->ndyn)
            return fd_storage_refuse(FS_CONTEXT);
        // The bounds above cover all ndyn writes. Resolve straight into
        // this private plan, keeping the live binding untouched on failure.
        uint32_t *offsets = out->dofs + g_fd.at[s->set];
        if (!set_memo_get(st, s, offsets)) return fd_storage_refuse(FS_MEMO);
        const set_memo_t *m = g_smcur[st];
        if (m->set != g_fd.sets[s->set]) return fd_storage_refuse(FS_SET);
        if (g_num_um != g_fd.k.um[st] || g_num_im != g_fd.k.im[st])
            return fd_storage_refuse(FS_NUMERIC);
        out->hash[st] = m->h; out->hash_mask |= 1u << st;
        if (refresh) out->stages |= 1u << st;
    }
    // Pool backing or concurrent registry changes during resolution require the
    // full path. No Vulkan descriptor bind has happened on any refusal.
    if (g_fd.epoch != g_set_epoch || g_fd.gen != g_cmd_gen || S.pass_open != 1 ||
        g_fd.sub_pass != g_sub_pass || S.bound_pipe != g_fd.p || g_fd.pool != vk_pool_gen() ||
        g_fd.tex != g_tex_gen || g_fd.samp != __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE))
        return fd_storage_refuse(FS_MOVED);
    for (int set = 1; set < g_fd.nsets; set++) {
        uint32_t at = g_fd.at[set], end = g_fd.at[set + 1];
        if (end > g_fd.ndofs || at > end) return fd_storage_refuse(FS_CONTEXT);
        if (memcmp(out->dofs + at, g_fd.dall + at, (size_t)(end - at) * sizeof(uint32_t))) {
            if (out->lo < 0) out->lo = set; out->hi = set;
        }
    }
    g_fstorage_n[FS_READY]++; return 1;
}
// stage_set writes each newly allocated set once; memo/content hits never rewrite
// it. The slot allocator does not hand it out again until fence-completed recycle,
// which changes g_set_epoch. The plan excludes mutable set 0 tables. Thus these
// templates stay immutable from the previous canonical bind through this update.
typedef struct {
    VkPipelineLayout layout;
    uint32_t first, nsets, ndofs;
} fd_storage_bind;
static void fd_storage_bind_call(VkCommandBuffer cb, const void *arg) {
    const fd_storage_bind *a = arg;
    const VkDescriptorSet *sets = (const void *)(a + 1);
    const uint32_t *offsets = (const void *)(sets + a->nsets);
    // Raw driver export, never the wrapped Vulkan entry point: the recorder must
    // not enqueue its own fallback. Both return values already performed the bind.
    uint32_t native = V.tu_x_bind_offsets(cb, a->layout, a->first, a->nsets, sets, a->ndofs, offsets);
    atomic_fetch_add_explicit(&g_fstorage_offset_n[native != 0], 1, memory_order_relaxed);
}
static void fd_storage_bind_offsets(VkCommandBuffer cb, uint32_t first, uint32_t nsets,
                                    const VkDescriptorSet *sets, uint32_t ndofs, const uint32_t *offsets) {
    if (!V.tu_x_bind_offsets) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_bc.lay, first, nsets, sets, ndofs, offsets);
        g_fstorage_n[FS_BIND_LEGACY]++;
        return;
    }
    if (!vk_dq_active()) {
        // No recorder: consume the already resolved arrays directly, without a
        // payload copy or atomic RMW on this replay-owned path.
        uint32_t native = V.tu_x_bind_offsets(cb, g_bc.lay, first, nsets, sets, ndofs, offsets);
        g_fstorage_offset_direct[native != 0]++;
        return;
    }
    // Owned, bounded DQ payload: no pointers into replay's mutable cache or stack.
    union {
        fd_storage_bind align;
        uint8_t bytes[sizeof(fd_storage_bind) + VK_NSETS * sizeof(VkDescriptorSet) + 3 * 96 * sizeof(uint32_t)];
    } payload;
    fd_storage_bind *a = &payload.align;
    *a = (fd_storage_bind){g_bc.lay, first, nsets, ndofs};
    VkDescriptorSet *owned_sets = (void *)(a + 1);
    uint32_t *owned_offsets = (void *)(owned_sets + nsets);
    memcpy(owned_sets, sets, (size_t)nsets * sizeof *sets);
    memcpy(owned_offsets, offsets, (size_t)ndofs * sizeof *offsets);
    void vk_dq_call(VkCommandBuffer, void (*)(VkCommandBuffer, const void *), const void *, uint32_t);
    vk_dq_call(cb, fd_storage_bind_call, a,
        (uint32_t)(sizeof *a + (size_t)nsets * sizeof *sets + (size_t)ndofs * sizeof *offsets));
}
static void fd_storage_apply(VkCommandBuffer cb, const fd_storage_plan *p) {
    if (p->lo >= 0) {
        uint32_t first = g_fd.at[p->lo], end = g_fd.at[p->hi + 1];
        fd_storage_bind_offsets(cb, (uint32_t)p->lo, (uint32_t)(p->hi - p->lo + 1),
            g_fd.sets + p->lo, end - first, p->dofs + first);
        memcpy(g_bc.dofs + first, p->dofs + first, (size_t)(end - first) * sizeof(uint32_t));
        memcpy(g_fd.dall + first, p->dofs + first, (size_t)(end - first) * sizeof(uint32_t));
        g_fstorage_n[FS_BIND]++;
    }
    // Canonical stage_set conservatively invalidates readback tracking for SSBOs.
    // Keep that bookkeeping even though this path does not collect descriptors.
    if (p->stages) vk_readback_unknown();
    for (int st = 0; st < 3; st++) if (p->changed & (1u << st))
        memcpy(g_fd.ssbo[st], S.ssbo[st], sizeof g_fd.ssbo[st]);
    memcpy(g_fd.stage_gen, g_ssbo_gen, sizeof g_fd.stage_gen);
    g_fd.ssbo_gen = g_ssbo_gen[0] + g_ssbo_gen[1] + g_ssbo_gen[2];
    g_fstorage_n[FS_TAKEN]++;
}
static void fd_storage_verify(const fd_storage_plan *expected, VkPipeline pipeline,
                              const pkey *key, int nsets, const VkDescriptorSet *sets,
                              VkDescriptorSet table, uint32_t ndofs, const uint32_t *offsets) {
    g_fstorage_n[FS_CHECKED]++;
    int bad_pipe = pipeline != g_fd.p || memcmp(key, &g_fd.k, sizeof *key);
    int bad_offsets = ndofs != g_fd.ndofs || memcmp(offsets, expected->dofs, (size_t)ndofs * sizeof(uint32_t));
    int bad_sets = nsets != g_fd.nsets || table != g_fd.tbl;
    for (int st = 0; st < 3; st++) if (expected->hash_mask & (1u << st))
        bad_sets |= expected->hash[st] != g_fstorage_verify_hash[st];
    // Canonical recollection may allocate a second handle for identical contents.
    // Compare descriptor hashes, as the existing set-memo verifier does.
    if (!bad_sets && nsets == g_fd.nsets &&
        memcmp(sets + 1, g_fd.sets + 1, (size_t)(nsets - 1) * sizeof *sets)) g_fstorage_n[FS_ALIAS]++;
    if (bad_pipe || bad_offsets || bad_sets) {
        uint64_t n = ++g_fstorage_n[FS_BAD];
        if (n <= 16 || !(n & (n - 1)))
            VKLOG("[RED] fast storage check at present %llu draw %d: pipeline %d offsets %d descriptors %d (difference %llu)",
                (unsigned long long)g_tex_frame, g_draw_i, bad_pipe, bad_offsets, bad_sets, (unsigned long long)n);
    }
}
