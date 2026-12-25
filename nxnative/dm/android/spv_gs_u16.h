// Optional lowering of the translator's packed halfword store in geometry
// shaders. Only for a translated STG.U16 stream with non-overlapping stores.
// A general Vulkan atomic sequence does not provide that guarantee. Never
// enable for arbitrary shaders or guest atomics. The original helper remains
// in the module for odd addresses. The new buffer view uses the same binding.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Recognize the compact form emitted by GlobalToStorage. Check its operand
// graph, including retry, not just the presence of a bitfield insert and CAS.
// The indices below are local instruction positions, independent of result IDs.
static int gs16_body(const uint32_t **x) {
    static const uint16_t op[] = {
        54,55,55,248,59,59,59,59,62,                   // function, parameters, locals
        61,194,124,62,61,124,65,241,124,62,            // word = atomicOr(buf[addr>>2], 0)
        249,248,246,249,248,                           // loop header
        61,124,65,61,124,61,124,61,124,61,199,196,124,201,230,62,
        61,124,61,171,168,62,61,247,250,248,249,248,  // exit on success
        61,124,62,249,248,250,248,62,253,56            // carry failed observation
    };
    static const uint8_t size[] = {
        5,3,3,2,4,4,4,4,3, 4,5,4,3,4,4,6,7,4,3,
        2,2,4,2,2, 4,4,6,4,4,4,4,4,4,4,5,5,4,7,9,3,
        4,4,4,5,4,3,4,3,4,2,2,2, 4,4,3,2,2,4,2,3,1,1
    };
    for (size_t i = 0; i < 62; i++)
        if (x[i][0] != ((uint32_t)size[i]<<16 | op[i])) return 0;

#define GS16_ID(i) x[i][2]
#define GS16_SRC(i,j) (x[i][3] == GS16_ID(j))
#define GS16_SAVE(i,j,k) (x[i][1] == GS16_ID(j) && x[i][2] == GS16_ID(k))
#define GS16_LABEL(i) x[i][1]
    if (!GS16_SRC(9,1) || !GS16_SRC(10,9) || !GS16_SRC(11,10) ||
        !GS16_SAVE(12,4,11) || !GS16_SRC(13,4) || !GS16_SRC(14,13) ||
        x[15][5] != GS16_ID(14) || !GS16_SRC(16,15) || !GS16_SRC(17,16) ||
        !GS16_SAVE(18,5,17)) return 0;
    if (!GS16_SRC(24,4) || !GS16_SRC(25,24) || x[26][5] != GS16_ID(25) ||
        x[26][3] != x[15][3] || x[26][4] != x[15][4] ||
        !GS16_SRC(27,5) || !GS16_SRC(28,27) || !GS16_SRC(29,5) ||
        !GS16_SRC(30,29) || !GS16_SRC(31,2) || !GS16_SRC(32,31) ||
        !GS16_SRC(33,1) || !GS16_SRC(34,33) || !GS16_SRC(35,34) ||
        !GS16_SRC(36,35) || !GS16_SRC(37,30) || x[37][4] != GS16_ID(32) ||
        x[37][5] != GS16_ID(36) || !GS16_SRC(38,26) || x[38][7] != GS16_ID(37) ||
        x[38][8] != GS16_ID(28) || !GS16_SAVE(39,6,38)) return 0;
    if (!GS16_SRC(40,6) || !GS16_SRC(41,40) || !GS16_SRC(42,5) ||
        !GS16_SRC(43,41) || x[43][4] != GS16_ID(42) || !GS16_SRC(44,43) ||
        !GS16_SAVE(45,7,44) || !GS16_SRC(46,7) || x[48][1] != GS16_ID(46) ||
        !GS16_SRC(52,6) || !GS16_SRC(53,52) || !GS16_SAVE(54,5,53)) return 0;
    return x[8][1] == GS16_ID(7) && x[59][1] == GS16_ID(7) &&
           x[19][1] == GS16_LABEL(20) && x[21][1] == GS16_LABEL(58) &&
           x[21][2] == GS16_LABEL(56) && x[22][1] == GS16_LABEL(23) &&
           x[47][1] == GS16_LABEL(51) && x[48][2] == GS16_LABEL(49) &&
           x[48][3] == GS16_LABEL(51) && x[50][1] == GS16_LABEL(58) &&
           x[55][1] == GS16_LABEL(56) && x[57][2] == GS16_LABEL(20) &&
           x[57][3] == GS16_LABEL(58);
#undef GS16_ID
#undef GS16_SRC
#undef GS16_SAVE
#undef GS16_LABEL
}

// The second view starts at byte zero. Ensure the original view is
// exactly a single unsized, tightly packed array at that same offset.
static int gs16_layout(const uint32_t *w, size_t fn, uint32_t buf, uint32_t word) {
    uint32_t id = buf, block = 0, array = 0;
    const unsigned chain[] = {59, 32, 30, 29}; // variable, pointer, struct, array
    for (unsigned k = 0; k < 4; k++) {
        unsigned found = 0;
        for (size_t i = 5; i < fn; i += w[i]>>16) {
            const uint32_t *a = w+i;
            if ((a[0]&65535) != chain[k] || (a[0]>>16) != (k < 2 ? 4 : 3)) continue;
            if (a[k ? 1 : 2] != id) continue;
            if (k < 2 && a[k ? 2 : 3] != 2) return 0; // Uniform
            id = a[k == 0 ? 1 : k == 1 ? 3 : 2];
            if (k == 1) block = id;
            if (k == 2) array = id;
            found = 1;
            break;
        }
        if (!found) return 0;
    }
    if (id != word) return 0;
    unsigned seen = 0;
    for (size_t i = 5; i < fn; i += w[i]>>16) {
        const uint32_t *a = w+i;
        unsigned op = *a&65535, l = *a>>16;
        if (op == 21 && l == 4 && a[1] == word && a[2] == 32 && !a[3]) seen |= 1;
        if (op == 71 && l >= 3 && a[1] == block) {
            if (l != 3 || a[2] != 3) return 0;
            seen |= 2;
        }
        if (op == 71 && l >= 3 && a[1] == array) {
            if (l != 4 || a[2] != 6 || a[3] != 4) return 0;
            seen |= 4;
        }
        if (op == 72 && l >= 3 && a[1] == block) {
            if (l != 5 || a[2] || a[3] != 35 || a[4]) return 0;
            seen |= 8;
        }
    }
    return seen == 15;
}

// Return a newly allocated module, or zero to leave the caller's input alone.
// Input is a validated, translated module, before pipeline-specific variants.
static size_t spv_gs_u16(const uint32_t *w, size_t n, uint32_t **out) {
    if (n < 5 || w[0] != 0x07230203 || w[1] != 0x10300 || w[3] > (1u<<20) ||
        n > (1u<<24)) return 0;
    const uint32_t *x[62];
    size_t types = 0, fn = 0, k = 62;
    unsigned found = 0, entry = 0;
    for (size_t i = 5; i < n;) {
        unsigned l = w[i]>>16, op = w[i]&65535;
        if (!l || l > n-i) return 0;
        if (op == 15) {
            if (l < 4 || w[i+1] != 3 || entry) return 0;
            entry = 1;
        }
        if (op == 21 && l == 4 && w[i+2] == 16) return 0;
        if (op == 73 || op == 74 || op == 75) return 0;
        if (op >= 19 && op <= 39 && !types) types = i;
        if (op == 54) {
            if (!fn) fn = i;
            if (!found) k = 0;
        }
        if (!found && k < 62) {
            x[k++] = w+i;
            if (k == 62) found = gs16_body(x);
        }
        i += l;
    }
    if (!found || !types || !entry || types >= fn) return 0;

    uint32_t buf = x[15][3], ty = x[9][1], bt = x[43][1], addr = x[9][2];
    if (x[1][1] != x[2][1] || !gs16_layout(w, fn, buf, x[16][1])) return 0;
    uint32_t zero = x[15][4], one = 0, set = ~0u, bind = ~0u;
    unsigned seen = 0;
    for (size_t i = 5; i < n; i += w[i]>>16) {
        const uint32_t *a = w+i;
        unsigned op = *a&65535, l = *a>>16;
        if (op == 71 && l >= 3 && a[1] == buf) {
            if (l != 4) return 0;
            if (a[2] == 33) bind = a[3];
            else if (a[2] == 34) set = a[3];
            else return 0;
        }
        if (op == 21 && l == 4 && a[1] == ty && a[2] == 32) seen |= 1;
        if (op == 41 && l == 3 && a[2] == x[57][1]) seen |= 2;
        if (op == 43 && l == 4) {
            if (a[1] == ty && a[3] == 1) one = a[2];
            if (a[2] == x[37][6] && a[3] == 16) seen |= 4;
            if (a[2] == x[10][4] && a[3] == 2) seen |= 8;
            if (a[2] == x[34][4] && a[2] == x[35][4] && a[3] == 3) seen |= 16;
            if (a[2] == zero && a[1] == ty && a[3] == 0) seen |= 32;
            if (a[2] == x[16][6] && a[3] == 0) seen |= 64;
            if (a[2] == x[16][5] && a[3] == 0) seen |= 128;
            if (a[2] == x[38][5] && a[3] == 0) seen |= 256;
            if (a[2] == x[38][6] && a[3] == 0) seen |= 512;
        }
        // Only the helper may reference this buffer. A literal equal to its
        // ID is a conservative miss. Refuse pointer escape and other accesses.
        if (i >= fn && a != x[15] && a != x[26])
            for (unsigned j = 1; j < l; j++) if (a[j] == buf) return 0;
    }
    if (!one || bind == ~0u || set == ~0u || seen != 1023) return 0;

    // A BufferBlock containing an array of uint16, stride two. No Int16
    // arithmetic is needed. The only 16-bit value goes straight to OpStore.
    uint32_t h = w[3], arr = h+1, st = h+2, ps = h+3, ph = h+4, b = h+5;
    uint32_t odd = h+6, ok = h+7, fast = h+8, slow = h+9;
    uint32_t idx = h+10, val = h+11, v16 = h+12, p = h+13;
    uint32_t *r = malloc((n+88) * sizeof *r);
    if (!r) return 0;
    size_t j = 5;
#define GS16_EMIT(op, ...) do { \
    uint32_t z[] = {0, __VA_ARGS__}; z[0] = ((sizeof z / 4)<<16) | (op); \
    memcpy(r+j, z, sizeof z); j += sizeof z / 4; \
} while (0)
    memcpy(r, w, 20);
    r[3] = h+14;
    GS16_EMIT(17, 4433);  // StorageBuffer16BitAccess
    for (size_t i = 5; i < n;) {
        size_t l = w[i]>>16;
        if (i == types) {
            GS16_EMIT(71, arr, 6, 2);
            GS16_EMIT(71, st, 3);
            GS16_EMIT(72, st, 0, 35, 0);
            GS16_EMIT(71, b, 34, set);
            GS16_EMIT(71, b, 33, bind);
        }
        if (i == fn) {
            GS16_EMIT(21, h, 16, 0);
            GS16_EMIT(29, arr, h);
            GS16_EMIT(30, st, arr);
            GS16_EMIT(32, ps, 2, st);
            GS16_EMIT(32, ph, 2, h);
            GS16_EMIT(59, ps, b, 2);
        }
        if (w+i == x[10]) {
            GS16_EMIT(199, ty, odd, addr, one);
            GS16_EMIT(170, bt, ok, odd, zero);
            GS16_EMIT(247, slow, 0);
            GS16_EMIT(250, ok, fast, slow);
            GS16_EMIT(248, fast);
            GS16_EMIT(194, ty, idx, addr, one);  // logical shift
            GS16_EMIT(61, ty, val, x[2][2]);
            GS16_EMIT(113, h, v16, val);
            GS16_EMIT(65, ph, p, b, zero, idx);
            GS16_EMIT(62, p, v16);
            GS16_EMIT(253);
            GS16_EMIT(248, slow);
        }
        memcpy(r+j, w+i, l*4);
        i += l;
        j += l;
    }
#undef GS16_EMIT
    *out = r;
    return j;
}
