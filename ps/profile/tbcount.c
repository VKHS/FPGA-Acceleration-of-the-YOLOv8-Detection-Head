/* QEMU TCG plugin: how often every translated block ran, and a two-level data cache.
 *
 *   qemu-arm -plugin libtbcount.so,out=profile.txt[,cache=1] program ...
 *
 * Output: one line "T address instructions executions" per block, then "M ..." lines with the cache totals.
 * Cache geometry of the Zynq-7000: L1 data 32 KiB, 4 ways; L2 512 KiB, 8 ways; lines of 32 bytes; LRU here.
 */
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct { uint64_t pc, n, count; } Block;
static GHashTable *blocks;
static GMutex lock;
static const char *out = "profile.txt";
static int cache;

enum { LINE = 5, S1 = 256, W1 = 4, S2 = 2048, W2 = 8 };
static uint32_t t1[S1][W1], t2[S2][W2];
static uint32_t a1[S1][W1], a2[S2][W2], now;
static uint64_t acc, bytes, miss1, miss2, wr, seq1, seq2;
static uint32_t last_line2;

static int touch(uint32_t *tag, uint32_t *age, int ways, uint32_t t) {
    int v = 0;
    for (int i = 0; i < ways; i++) {
        if (tag[i] == t) { age[i] = now; return 1; }
        if (age[i] < age[v]) v = i;
    }
    tag[v] = t;
    age[v] = now;
    return 0;
}

static void mem(unsigned int cpu, qemu_plugin_meminfo_t info, uint64_t va, void *u) {
    const int size = 1 << qemu_plugin_mem_size_shift(info);
    acc++;
    bytes += size;
    wr += qemu_plugin_mem_is_store(info);
    for (uint32_t l = (uint32_t)va >> LINE, e = ((uint32_t)va + size - 1) >> LINE; l <= e; l++) {
        now++;
        if (touch(t1[l % S1], a1[l % S1], W1, l + 1)) continue;
        miss1++;
        if (touch(t2[l % S2], a2[l % S2], W2, l + 1)) continue;
        miss2++;
        if (l == last_line2 + 1) seq2++;
        last_line2 = l;
    }
}

static void translate(qemu_plugin_id_t id, struct qemu_plugin_tb *tb) {
    const uint64_t pc = qemu_plugin_tb_vaddr(tb), n = qemu_plugin_tb_n_insns(tb), key = pc * 1024 + n;
    g_mutex_lock(&lock);
    Block *b = g_hash_table_lookup(blocks, &key);
    if (!b) {
        uint64_t *k = g_new(uint64_t, 1);
        *k = key;
        b = g_new0(Block, 1);
        b->pc = pc;
        b->n = n;
        g_hash_table_insert(blocks, k, b);
    }
    g_mutex_unlock(&lock);
    qemu_plugin_register_vcpu_tb_exec_inline(tb, QEMU_PLUGIN_INLINE_ADD_U64, &b->count, 1);
    if (cache)
        for (size_t i = 0; i < n; i++)
            qemu_plugin_register_vcpu_mem_cb(qemu_plugin_tb_get_insn(tb, i), mem, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW, NULL);
}

static void finish(qemu_plugin_id_t id, void *p) {
    FILE *f = fopen(out, "w");
    GHashTableIter it;
    gpointer k, v;
    g_hash_table_iter_init(&it, blocks);
    while (g_hash_table_iter_next(&it, &k, &v)) {
        Block *b = v;
        if (b->count) fprintf(f, "T %" PRIx64 " %" PRIu64 " %" PRIu64 "\n", b->pc, b->n, b->count);
    }
    if (cache)
        fprintf(f, "M accesses %" PRIu64 " bytes %" PRIu64 " stores %" PRIu64 " l1_misses %" PRIu64 " l2_misses %" PRIu64 " l2_sequential %" PRIu64 "\n",
                acc, bytes, wr, miss1, miss2, seq2);
    fclose(f);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv) {
    blocks = g_hash_table_new(g_int64_hash, g_int64_equal);
    for (int i = 0; i < argc; i++) {
        if (!strncmp(argv[i], "out=", 4)) out = g_strdup(argv[i] + 4);
        if (!strncmp(argv[i], "cache=", 6)) cache = atoi(argv[i] + 6);
    }
    qemu_plugin_register_vcpu_tb_trans_cb(id, translate);
    qemu_plugin_register_atexit_cb(id, finish, NULL);
    return 0;
}
