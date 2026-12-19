/*
 * Surgical V3-DSV41 — Milestone M2 Multi-Ring io_uring + O_DIRECT NVMe Engram Engine
 * Copyright 2026 Jeff (@jeff-defuser) and Contributors.
 * Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).
 *
 * Architecture:
 *   - Pure Linux raw io_uring syscalls (<linux/io_uring.h>) + strict O_DIRECT
 *     (zero liburing-dev dependency, zero Linux page-cache shadow, zero silent fallback).
 *   - 2..4 independent io_uring rings (512 entries each), driven by 1 coordinator +
 *     (num_rings - 1) persistent helper worker threads for zero-wait async Layer-0 prefetch.
 *   - 2-level priority scheduler: HIGH (Layer 1, 0.6ms budget) always preempts LOW
 *     (Layer 14, 8.5ms budget) so Layer-14 bursts never head-of-line block Layer 1.
 *   - Separate zero-straddle 4,096B-aligned files (M1 pack_engram_tp2.py contract):
 *       * .weights.bin: 256 B/row (16 rows / 4,096 B sector)
 *       * .scales.bin :   8 B/row (512 rows / 4,096 B sector)
 *   - Carbon Directive 2 (ENGRAM_PIN_SCALES=auto|0|1):
 *       * pin_scales=1: full O_DIRECT RAM load of .scales.bin (2.86 GiB/rank total) ->
 *         only 1 NVMe 4K read per uncached row (50% IOPS reduction).
 *       * pin_scales=0: 128 MiB 4K-sector 8-way LRU cache for .scales.bin + coalesced
 *         io_uring submission on misses.
 *       * pin_scales=-1 (auto): inspects /proc/meminfo MemAvailable against headroom.
 *   - 1.0 GiB pinned 8-way set-associative Clock-LFU hot-row cache (zero runtime malloc,
 *     prefill-thrash resistant).
 *   - Monotonic local_row LSD radix sort + exact 4K sector deduplication for prefill bursts.
 *   - Active-inference NVMe APST keepalive thread preventing the 1.97 ms cold wakeup spike.
 *   - Carbon Directive 1: Exact C11 2/3/4-gram hasher matching upstream vLLM
 *     vllm/models/deepseek_v41/common/engram.py (_hash_ids_kernel) bit-for-bit.
 */

#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define ENGRAM_SECTOR_BYTES      4096U
#define ENGRAM_WEIGHT_ROW_BYTES  256U
#define ENGRAM_SCALE_ROW_BYTES   8U
#define ENGRAM_WEIGHT_ROWS_SHIFT 4U   /* 16 rows per 4096B sector */
#define ENGRAM_WEIGHT_ROWS_MASK  15U
#define ENGRAM_SCALE_ROWS_SHIFT  9U   /* 512 rows per 4096B sector */
#define ENGRAM_SCALE_ROWS_MASK   511U

#define ENGRAM_MAX_LAYERS        8
#define ENGRAM_MAX_RINGS         4
#define ENGRAM_MAX_REQUESTS      64
#define ENGRAM_ROW_CACHE_WAYS    8
#define ENGRAM_SCALE_CACHE_WAYS  8
#define ENGRAM_SCALE_LOCK_STRIPES 256
#define ENGRAM_INVALID_KEY       UINT64_MAX
#define ENGRAM_DEAD_ID           (-1)
#define ENGRAM_KEEPALIVE_ACTIVE_WINDOW_NS 5000000000ULL /* 5s active-inference window */

#ifndef __NR_io_uring_setup
#if defined(__aarch64__) || defined(__x86_64__)
#define __NR_io_uring_setup    425
#define __NR_io_uring_enter    426
#define __NR_io_uring_register 427
#endif
#endif

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, unsigned to_submit,
                                     unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags,
                        NULL, (size_t)0);
}

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t hash_u64(uint64_t x) {
    /* SplitMix64 finalizer: fast, strong avalanche for set indexing */
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint32_t fast_range_u32(uint64_t h, uint32_t n) {
    return (uint32_t)(((uint64_t)(uint32_t)h * (uint64_t)n) >> 32);
}

/* ============================================================================
 * Public Statistics Struct
 * ============================================================================ */

typedef struct {
    int32_t  num_rings;
    int32_t  ring_entries;
    int32_t  pin_scales_effective;
    int32_t  row_cache_mlocked;
    int32_t  keepalive_interval_ms;
    int32_t  num_layers;
    uint64_t row_cache_bytes;
    uint64_t row_cache_capacity_rows;
    uint64_t scale_cache_bytes;
    uint64_t scale_cache_capacity_sectors;
    uint64_t scales_pinned_bytes;
    double   scales_pin_elapsed_ms;
    uint64_t total_rows_requested;
    uint64_t invalid_rows_zeroed;
    uint64_t row_cache_hits;
    uint64_t row_cache_misses;
    uint64_t scale_cache_hits;
    uint64_t scale_cache_misses;
    uint64_t weight_nvme_reads;
    uint64_t scale_nvme_reads;
    uint64_t dedup_saved_weight_reads;
    uint64_t dedup_saved_scale_reads;
    uint64_t keepalive_pings;
    uint64_t total_requests;
    double   last_request_us;
} engram_stats_t;

/* ============================================================================
 * Internal Structures
 * ============================================================================ */

typedef struct {
    uint32_t local_row;
    uint32_t out_idx;
} miss_entry_t;

typedef struct {
    uint64_t sector_idx;
    uint32_t miss_start;
    uint32_t miss_count;
} uniq_sector_t;

typedef struct {
    int       ring_fd;
    uint32_t  sq_entries;
    uint32_t  cq_entries;

    void     *sq_mmap;
    size_t    sq_mmap_sz;
    void     *cq_mmap;
    size_t    cq_mmap_sz;
    int       single_mmap;

    struct io_uring_sqe *sqes;
    size_t    sqes_mmap_sz;

    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_ring_mask;
    uint32_t *sq_array;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_ring_mask;
    struct io_uring_cqe *cqes;

    uint8_t  *dma_buf;       /* sq_entries * 4096B, 4096B-aligned */
    uint16_t *free_slots;    /* stack of available DMA slot indices */
    uint32_t *slot_item_idx; /* maps slot -> index in current uniq array */
    uint8_t  *slot_is_scale; /* maps slot -> 0=weight, 1=scale */
} engram_ring_t;

typedef struct {
    int      registered;
    int      weights_fd;
    int      scales_fd;
    int64_t  part_num_embeddings;
    int64_t  vocab_start_idx;
    int      head_start;
    int      part_n_hash_cols;
    uint64_t weights_file_bytes;
    uint64_t scales_file_bytes;
    uint8_t *scales_ram;     /* non-NULL when pin_scales == 1 */
} engram_layer_t;

/* 1.0 GiB 8-way set-associative Clock-LFU hot-row cache */
typedef struct {
    uint32_t  num_sets;
    uint64_t  capacity_rows;
    uint64_t  total_bytes;
    int       mlocked;
    void     *raw_alloc;
    uint64_t *keys;          /* [num_sets * 8] */
    uint8_t  *meta;          /* [num_sets * 8]: 2-bit freq/clock (0..3) */
    uint8_t  *clock_hand;    /* [num_sets] */
    uint8_t  *weights;       /* [num_sets * 8 * 256] */
    uint8_t  *scales;        /* [num_sets * 8 * 8] */
} row_cache_t;

/* 128 MiB 8-way set-associative LRU 4K-sector cache for scales.bin (pin_scales=0) */
typedef struct {
    uint32_t  num_sets;
    uint64_t  capacity_sectors;
    uint64_t  total_bytes;
    void     *raw_alloc;
    uint64_t *keys;          /* [num_sets * 8] */
    uint64_t *lru_stamp;     /* [num_sets * 8] monotonic tick */
    uint8_t  *sectors;       /* [num_sets * 8 * 4096] */
    atomic_uint_fast64_t tick;
    pthread_mutex_t stripe_locks[ENGRAM_SCALE_LOCK_STRIPES];
} scale_cache_t;

typedef enum {
    REQ_FREE = 0,
    REQ_QUEUED = 1,
    REQ_RUNNING = 2,
    REQ_DONE = 3,
} req_state_t;

typedef struct {
    int64_t        req_id;
    req_state_t    state;
    int            layer_idx;
    const int32_t *row_ids;
    int64_t        n_rows;
    int            is_global_ids;
    int            priority;     /* 1 = HIGH (L1), 0 = LOW (L14) */
    uint8_t       *out_weights;
    uint8_t       *out_scales;
    int            status;       /* 0 on success, -errno on failure */
    double         elapsed_us;
} engram_req_t;

typedef struct engram_engine engram_engine_t;

typedef struct {
    engram_engine_t *eng;
    int              ring_idx;
    pthread_t        thread;
} ring_worker_arg_t;

struct engram_engine {
    int            num_rings;
    int            ring_entries;
    int            pin_scales_mode;      /* -1=auto, 0=off, 1=on */
    int            pin_scales_effective; /* resolved 0 or 1 */
    uint64_t       scale_cache_target_bytes;
    uint64_t       min_free_ram_bytes;
    int            scales_resolved;

    engram_ring_t  rings[ENGRAM_MAX_RINGS];
    engram_layer_t layers[ENGRAM_MAX_LAYERS];
    int            num_layers;

    row_cache_t    row_cache;
    scale_cache_t  scale_cache;

    /* Reusable coordinator scratch arrays (zero runtime malloc after warm-up) */
    miss_entry_t  *miss_w;
    miss_entry_t  *miss_tmp;
    uniq_sector_t *uniq_w;
    miss_entry_t  *miss_s;
    uniq_sector_t *uniq_s;
    size_t         miss_cap;
    size_t         uniq_w_cap;
    size_t         uniq_s_cap;

    /* Request table + 2-level priority queue */
    pthread_mutex_t req_mu;
    pthread_cond_t  req_cv;       /* wakes coordinator */
    pthread_cond_t  done_cv;      /* wakes callers in wait_request */
    engram_req_t    reqs[ENGRAM_MAX_REQUESTS];
    int64_t         next_req_id;
    int             high_q[ENGRAM_MAX_REQUESTS];
    int             high_head, high_tail, high_count;
    int             low_q[ENGRAM_MAX_REQUESTS];
    int             low_head, low_tail, low_count;
    int             shutdown;
    atomic_int      queued_atomic;
    atomic_int      shutdown_atomic;
    atomic_uint_fast64_t spin_wait_ns;

    /* Parallel ring fan-out barrier (Coordinator + helper threads 1..num_rings-1) */
    pthread_mutex_t fan_mu;
    pthread_cond_t  fan_start_cv;
    pthread_cond_t  fan_done_cv;
    uint64_t        fan_gen;
    atomic_uint_fast64_t fan_gen_atomic;
    atomic_int      fan_helpers_done_atomic;
    int             fan_active_helpers;
    int             fan_helpers_done;
    int             fan_err;

    /* Current parallel slice context (read-only by helpers during fan-out) */
    const engram_layer_t *cur_layer;
    uint8_t              *cur_out_w;
    uint8_t              *cur_out_s;
    const miss_entry_t   *cur_miss_w;
    const uniq_sector_t  *cur_uniq_w;
    size_t                cur_n_uniq_w;
    const miss_entry_t   *cur_miss_s;
    const uniq_sector_t  *cur_uniq_s;
    size_t                cur_n_uniq_s;
    int                   cur_active_rings;

    pthread_t         coord_thread;
    ring_worker_arg_t helper_args[ENGRAM_MAX_RINGS];

    /* Active-inference NVMe APST keepalive */
    pthread_t         keepalive_thread;
    pthread_mutex_t   ka_mu;
    pthread_cond_t    ka_cv;
    int               keepalive_interval_ms;
    uint8_t          *ka_buf;
    atomic_uint_fast64_t last_nvme_io_ns;
    atomic_uint_fast64_t last_real_request_ns;
    atomic_uint_fast64_t keepalive_active_window_ns;

    /* Telemetry counters */
    uint64_t scales_pinned_bytes;
    double   scales_pin_elapsed_ms;
    uint64_t total_rows_requested;
    uint64_t invalid_rows_zeroed;
    uint64_t row_cache_hits;
    uint64_t row_cache_misses;
    uint64_t scale_cache_hits;
    uint64_t scale_cache_misses;
    uint64_t weight_nvme_reads;
    uint64_t scale_nvme_reads;
    uint64_t dedup_saved_weight_reads;
    uint64_t dedup_saved_scale_reads;
    atomic_uint_fast64_t keepalive_pings;
    uint64_t total_requests;
    double   last_request_us;
};

/* ============================================================================
 * System Memory Inspection (/proc/meminfo MemAvailable)
 * ============================================================================ */

static uint64_t read_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            if (sscanf(line + 13, " %" SCNu64, &kb) == 1) {
                break;
            }
        }
    }
    fclose(f);
    return kb * 1024ULL;
}

/* ============================================================================
 * Raw io_uring Ring Lifecycle & Execution
 * ============================================================================ */

static int ring_init(engram_ring_t *r, uint32_t entries) {
    memset(r, 0, sizeof(*r));
    r->ring_fd = -1;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    int fd = sys_io_uring_setup(entries, &p);
    if (fd < 0) return -errno;
    r->ring_fd = fd;
    r->sq_entries = p.sq_entries;
    r->cq_entries = p.cq_entries;

    size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cq_sz > sq_sz) sq_sz = cq_sz;
        cq_sz = sq_sz;
        r->single_mmap = 1;
    }

    r->sq_mmap = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (r->sq_mmap == MAP_FAILED) {
        r->sq_mmap = NULL;
        close(fd);
        r->ring_fd = -1;
        return -errno;
    }
    r->sq_mmap_sz = sq_sz;

    if (r->single_mmap) {
        r->cq_mmap = r->sq_mmap;
        r->cq_mmap_sz = sq_sz;
    } else {
        r->cq_mmap = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (r->cq_mmap == MAP_FAILED) {
            r->cq_mmap = NULL;
            munmap(r->sq_mmap, r->sq_mmap_sz);
            close(fd);
            r->ring_fd = -1;
            return -errno;
        }
        r->cq_mmap_sz = cq_sz;
    }

    r->sqes_mmap_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(NULL, r->sqes_mmap_sz, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) {
        r->sqes = NULL;
        if (!r->single_mmap && r->cq_mmap) munmap(r->cq_mmap, r->cq_mmap_sz);
        munmap(r->sq_mmap, r->sq_mmap_sz);
        close(fd);
        r->ring_fd = -1;
        return -errno;
    }

    uint8_t *sq_base = (uint8_t *)r->sq_mmap;
    uint8_t *cq_base = (uint8_t *)r->cq_mmap;
    r->sq_head      = (uint32_t *)(sq_base + p.sq_off.head);
    r->sq_tail      = (uint32_t *)(sq_base + p.sq_off.tail);
    r->sq_ring_mask = (uint32_t *)(sq_base + p.sq_off.ring_mask);
    r->sq_array     = (uint32_t *)(sq_base + p.sq_off.array);

    r->cq_head      = (uint32_t *)(cq_base + p.cq_off.head);
    r->cq_tail      = (uint32_t *)(cq_base + p.cq_off.tail);
    r->cq_ring_mask = (uint32_t *)(cq_base + p.cq_off.ring_mask);
    r->cqes         = (struct io_uring_cqe *)(cq_base + p.cq_off.cqes);

    for (uint32_t i = 0; i < r->sq_entries; ++i) {
        r->sq_array[i] = i;
    }

    void *dma = NULL;
    if (posix_memalign(&dma, ENGRAM_SECTOR_BYTES,
                       (size_t)r->sq_entries * ENGRAM_SECTOR_BYTES) != 0) {
        munmap(r->sqes, r->sqes_mmap_sz);
        if (!r->single_mmap && r->cq_mmap) munmap(r->cq_mmap, r->cq_mmap_sz);
        munmap(r->sq_mmap, r->sq_mmap_sz);
        close(fd);
        r->ring_fd = -1;
        return -ENOMEM;
    }
    r->dma_buf = (uint8_t *)dma;
    r->free_slots    = (uint16_t *)malloc(r->sq_entries * sizeof(uint16_t));
    r->slot_item_idx = (uint32_t *)malloc(r->sq_entries * sizeof(uint32_t));
    r->slot_is_scale = (uint8_t *)malloc(r->sq_entries * sizeof(uint8_t));
    if (!r->free_slots || !r->slot_item_idx || !r->slot_is_scale) {
        free(r->dma_buf);
        free(r->free_slots);
        free(r->slot_item_idx);
        free(r->slot_is_scale);
        munmap(r->sqes, r->sqes_mmap_sz);
        if (!r->single_mmap && r->cq_mmap) munmap(r->cq_mmap, r->cq_mmap_sz);
        munmap(r->sq_mmap, r->sq_mmap_sz);
        close(fd);
        r->ring_fd = -1;
        return -ENOMEM;
    }
    return 0;
}

static void ring_destroy(engram_ring_t *r) {
    if (r->free_slots) free(r->free_slots);
    if (r->slot_item_idx) free(r->slot_item_idx);
    if (r->slot_is_scale) free(r->slot_is_scale);
    if (r->dma_buf) free(r->dma_buf);
    if (r->sqes) munmap(r->sqes, r->sqes_mmap_sz);
    if (!r->single_mmap && r->cq_mmap) munmap(r->cq_mmap, r->cq_mmap_sz);
    if (r->sq_mmap) munmap(r->sq_mmap, r->sq_mmap_sz);
    if (r->ring_fd >= 0) close(r->ring_fd);
    memset(r, 0, sizeof(*r));
    r->ring_fd = -1;
}

/* ============================================================================
 * 1.0 GiB 8-Way Set-Associative Clock-LFU Hot-Row Cache
 * ============================================================================ */

static int row_cache_init(row_cache_t *c, uint64_t target_bytes) {
    memset(c, 0, sizeof(*c));
    if (target_bytes < 4096ULL) return 0;

    /* Per set: 8*8(keys) + 8*1(meta) + 1(hand, padded to 8) + 8*256(w) + 8*8(s) = 2192 B */
    const uint64_t bytes_per_set =
        ENGRAM_ROW_CACHE_WAYS * sizeof(uint64_t) +
        ENGRAM_ROW_CACHE_WAYS * sizeof(uint8_t) +
        8ULL +
        ENGRAM_ROW_CACHE_WAYS * ENGRAM_WEIGHT_ROW_BYTES +
        ENGRAM_ROW_CACHE_WAYS * ENGRAM_SCALE_ROW_BYTES;
    uint64_t nsets = target_bytes / bytes_per_set;
    if (nsets == 0) return 0;
    if (nsets > (uint64_t)UINT32_MAX) nsets = UINT32_MAX;

    size_t sz_keys    = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * sizeof(uint64_t);
    size_t sz_meta    = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * sizeof(uint8_t);
    size_t sz_hand    = (size_t)nsets * sizeof(uint8_t);
    size_t sz_weights = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * ENGRAM_WEIGHT_ROW_BYTES;
    size_t sz_scales  = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * ENGRAM_SCALE_ROW_BYTES;

    /* Align sub-regions to 64B cache lines inside one contiguous aligned allocation */
    size_t off_keys = 0;
    size_t off_meta = (off_keys + sz_keys + 63U) & ~63U;
    size_t off_hand = (off_meta + sz_meta + 63U) & ~63U;
    size_t off_w    = (off_hand + sz_hand + 4095U) & ~4095U;
    size_t off_s    = (off_w + sz_weights + 63U) & ~63U;
    size_t total    = (off_s + sz_scales + 4095U) & ~4095U;

    /* Trim nsets slightly if alignment padding exceeded target_bytes */
    while (total > target_bytes && nsets > 1) {
        nsets -= 16;
        if ((int64_t)nsets <= 0) { nsets = 1; break; }
        sz_keys    = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * sizeof(uint64_t);
        sz_meta    = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * sizeof(uint8_t);
        sz_hand    = (size_t)nsets * sizeof(uint8_t);
        sz_weights = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * ENGRAM_WEIGHT_ROW_BYTES;
        sz_scales  = (size_t)nsets * ENGRAM_ROW_CACHE_WAYS * ENGRAM_SCALE_ROW_BYTES;
        off_meta   = (off_keys + sz_keys + 63U) & ~63U;
        off_hand   = (off_meta + sz_meta + 63U) & ~63U;
        off_w      = (off_hand + sz_hand + 4095U) & ~4095U;
        off_s      = (off_w + sz_weights + 63U) & ~63U;
        total      = (off_s + sz_scales + 4095U) & ~4095U;
    }

    void *raw = NULL;
    if (posix_memalign(&raw, ENGRAM_SECTOR_BYTES, total) != 0) {
        return -ENOMEM;
    }
    madvise(raw, total, MADV_HUGEPAGE);
    c->mlocked = (mlock(raw, total) == 0) ? 1 : 0;

    uint8_t *base = (uint8_t *)raw;
    c->raw_alloc     = raw;
    c->num_sets      = (uint32_t)nsets;
    c->capacity_rows = nsets * ENGRAM_ROW_CACHE_WAYS;
    c->total_bytes   = (uint64_t)total;
    c->keys          = (uint64_t *)(base + off_keys);
    c->meta          = base + off_meta;
    c->clock_hand    = base + off_hand;
    c->weights       = base + off_w;
    c->scales        = base + off_s;

    memset(c->keys, 0xFF, sz_keys); /* ENGRAM_INVALID_KEY */
    memset(c->meta, 0, sz_meta);
    memset(c->clock_hand, 0, sz_hand);
    return 0;
}

static void row_cache_reset(row_cache_t *c) {
    if (!c->raw_alloc || c->num_sets == 0) return;
    memset(c->keys, 0xFF, (size_t)c->num_sets * ENGRAM_ROW_CACHE_WAYS * sizeof(uint64_t));
    memset(c->meta, 0, (size_t)c->num_sets * ENGRAM_ROW_CACHE_WAYS * sizeof(uint8_t));
    memset(c->clock_hand, 0, (size_t)c->num_sets * sizeof(uint8_t));
}

static void row_cache_destroy(row_cache_t *c) {
    if (c->raw_alloc) {
        if (c->mlocked) munlock(c->raw_alloc, (size_t)c->total_bytes);
        free(c->raw_alloc);
    }
    memset(c, 0, sizeof(*c));
}

static inline uint64_t make_row_key(int layer_idx, uint32_t local_row) {
    return ((uint64_t)(uint8_t)layer_idx << 56) | (uint64_t)local_row;
}

static inline int row_cache_lookup(row_cache_t *c, uint64_t key,
                                   uint8_t *dst_w, uint8_t *dst_s) {
    if (c->num_sets == 0) return 0;
    uint32_t set = fast_range_u32(hash_u64(key), c->num_sets);
    size_t base_way = (size_t)set * ENGRAM_ROW_CACHE_WAYS;
    const uint64_t *k = c->keys + base_way;
    for (int w = 0; w < ENGRAM_ROW_CACHE_WAYS; ++w) {
        if (k[w] == key) {
            size_t slot = base_way + (size_t)w;
            if (c->meta[slot] < 3U) c->meta[slot]++;
            memcpy(dst_w, c->weights + slot * ENGRAM_WEIGHT_ROW_BYTES, ENGRAM_WEIGHT_ROW_BYTES);
            memcpy(dst_s, c->scales  + slot * ENGRAM_SCALE_ROW_BYTES,  ENGRAM_SCALE_ROW_BYTES);
            return 1;
        }
    }
    return 0;
}

static inline void row_cache_insert(row_cache_t *c, uint64_t key,
                                    const uint8_t *src_w, const uint8_t *src_s,
                                    uint8_t init_prio) {
    if (c->num_sets == 0) return;
    uint32_t set = fast_range_u32(hash_u64(key), c->num_sets);
    size_t base_way = (size_t)set * ENGRAM_ROW_CACHE_WAYS;
    uint64_t *k = c->keys + base_way;
    uint8_t  *m = c->meta + base_way;

    /* Check if already present or find an empty slot */
    int empty = -1;
    for (int w = 0; w < ENGRAM_ROW_CACHE_WAYS; ++w) {
        if (k[w] == key) {
            if (m[w] < 3U) m[w]++;
            return;
        }
        if (empty < 0 && k[w] == ENGRAM_INVALID_KEY) empty = w;
    }

    int victim = empty;
    if (victim < 0) {
        /* 2-bit Clock-LFU scan: protects hot decode rows (prio 2..3) from prefill thrash */
        uint8_t hand = c->clock_hand[set];
        for (int tries = 0; tries < ENGRAM_ROW_CACHE_WAYS * 4; ++tries) {
            int idx = (hand + tries) & (ENGRAM_ROW_CACHE_WAYS - 1);
            if (m[idx] == 0) {
                victim = idx;
                c->clock_hand[set] = (uint8_t)((idx + 1) & (ENGRAM_ROW_CACHE_WAYS - 1));
                break;
            }
            m[idx]--;
        }
        if (victim < 0) {
            victim = hand & (ENGRAM_ROW_CACHE_WAYS - 1);
            c->clock_hand[set] = (uint8_t)((victim + 1) & (ENGRAM_ROW_CACHE_WAYS - 1));
        }
    }

    size_t slot = base_way + (size_t)victim;
    k[victim] = key;
    m[victim] = init_prio;
    memcpy(c->weights + slot * ENGRAM_WEIGHT_ROW_BYTES, src_w, ENGRAM_WEIGHT_ROW_BYTES);
    memcpy(c->scales  + slot * ENGRAM_SCALE_ROW_BYTES,  src_s, ENGRAM_SCALE_ROW_BYTES);
}

/* ============================================================================
 * 128 MiB 8-Way Set-Associative 4K-Sector LRU Cache for scales.bin (pin_scales=0)
 * ============================================================================ */

static int scale_cache_init(scale_cache_t *c, uint64_t target_bytes) {
    memset(c, 0, sizeof(*c));
    for (int i = 0; i < ENGRAM_SCALE_LOCK_STRIPES; ++i) {
        pthread_mutex_init(&c->stripe_locks[i], NULL);
    }
    atomic_init(&c->tick, 1);
    if (target_bytes < 65536ULL) return 0;

    const uint64_t bytes_per_set =
        ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t) +
        ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t) +
        ENGRAM_SCALE_CACHE_WAYS * ENGRAM_SECTOR_BYTES;
    uint64_t nsets = target_bytes / bytes_per_set;
    if (nsets == 0) return 0;
    if (nsets > (uint64_t)UINT32_MAX) nsets = UINT32_MAX;

    size_t sz_keys = (size_t)nsets * ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t);
    size_t sz_lru  = (size_t)nsets * ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t);
    size_t sz_sec  = (size_t)nsets * ENGRAM_SCALE_CACHE_WAYS * ENGRAM_SECTOR_BYTES;

    size_t off_keys = 0;
    size_t off_lru  = (off_keys + sz_keys + 63U) & ~63U;
    size_t off_sec  = (off_lru  + sz_lru  + 4095U) & ~4095U;
    size_t total    = (off_sec  + sz_sec  + 4095U) & ~4095U;

    while (total > target_bytes && nsets > 1) {
        nsets -= 4;
        if ((int64_t)nsets <= 0) { nsets = 1; break; }
        sz_keys = (size_t)nsets * ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t);
        sz_lru  = (size_t)nsets * ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t);
        sz_sec  = (size_t)nsets * ENGRAM_SCALE_CACHE_WAYS * ENGRAM_SECTOR_BYTES;
        off_lru = (off_keys + sz_keys + 63U) & ~63U;
        off_sec = (off_lru  + sz_lru  + 4095U) & ~4095U;
        total   = (off_sec  + sz_sec  + 4095U) & ~4095U;
    }

    void *raw = NULL;
    if (posix_memalign(&raw, ENGRAM_SECTOR_BYTES, total) != 0) {
        return -ENOMEM;
    }
    madvise(raw, total, MADV_HUGEPAGE);
    uint8_t *base = (uint8_t *)raw;
    c->raw_alloc        = raw;
    c->num_sets         = (uint32_t)nsets;
    c->capacity_sectors = nsets * ENGRAM_SCALE_CACHE_WAYS;
    c->total_bytes      = (uint64_t)total;
    c->keys             = (uint64_t *)(base + off_keys);
    c->lru_stamp        = (uint64_t *)(base + off_lru);
    c->sectors          = base + off_sec;

    memset(c->keys, 0xFF, sz_keys);
    memset(c->lru_stamp, 0, sz_lru);
    return 0;
}

static void scale_cache_reset(scale_cache_t *c) {
    if (!c->raw_alloc || c->num_sets == 0) return;
    memset(c->keys, 0xFF, (size_t)c->num_sets * ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t));
    memset(c->lru_stamp, 0, (size_t)c->num_sets * ENGRAM_SCALE_CACHE_WAYS * sizeof(uint64_t));
}

static void scale_cache_destroy(scale_cache_t *c) {
    if (c->raw_alloc) free(c->raw_alloc);
    for (int i = 0; i < ENGRAM_SCALE_LOCK_STRIPES; ++i) {
        pthread_mutex_destroy(&c->stripe_locks[i]);
    }
    memset(c, 0, sizeof(*c));
}

static inline uint64_t make_scale_sector_key(int layer_idx, uint64_t scale_sector) {
    return ((uint64_t)(uint8_t)layer_idx << 56) | (scale_sector & 0x00FFFFFFFFFFFFFFULL);
}

/* Single-threaded lookup during coordinator scan (no lock needed) */
static inline int scale_cache_lookup_unlocked(scale_cache_t *c, uint64_t sec_key,
                                              uint32_t in_sec_row, uint8_t *dst_s) {
    if (c->num_sets == 0) return 0;
    uint32_t set = fast_range_u32(hash_u64(sec_key), c->num_sets);
    size_t base_way = (size_t)set * ENGRAM_SCALE_CACHE_WAYS;
    const uint64_t *k = c->keys + base_way;
    for (int w = 0; w < ENGRAM_SCALE_CACHE_WAYS; ++w) {
        if (k[w] == sec_key) {
            size_t slot = base_way + (size_t)w;
            c->lru_stamp[slot] = atomic_fetch_add_explicit(&c->tick, 1, memory_order_relaxed);
            const uint8_t *sec = c->sectors + slot * ENGRAM_SECTOR_BYTES;
            memcpy(dst_s, sec + (size_t)in_sec_row * ENGRAM_SCALE_ROW_BYTES, ENGRAM_SCALE_ROW_BYTES);
            return 1;
        }
    }
    return 0;
}

/* Thread-safe striped insert during parallel ring CQE completion */
static void scale_cache_insert_locked(scale_cache_t *c, uint64_t sec_key,
                                      const uint8_t *sector_4k) {
    if (c->num_sets == 0) return;
    uint32_t set = fast_range_u32(hash_u64(sec_key), c->num_sets);
    pthread_mutex_t *lk = &c->stripe_locks[set & (ENGRAM_SCALE_LOCK_STRIPES - 1)];
    pthread_mutex_lock(lk);

    size_t base_way = (size_t)set * ENGRAM_SCALE_CACHE_WAYS;
    uint64_t *k = c->keys + base_way;
    uint64_t *st = c->lru_stamp + base_way;
    uint64_t now = atomic_fetch_add_explicit(&c->tick, 1, memory_order_relaxed);

    int victim = 0;
    uint64_t min_stamp = UINT64_MAX;
    for (int w = 0; w < ENGRAM_SCALE_CACHE_WAYS; ++w) {
        if (k[w] == sec_key) {
            st[w] = now;
            pthread_mutex_unlock(lk);
            return;
        }
        if (k[w] == ENGRAM_INVALID_KEY) {
            victim = w;
            break;
        }
        if (st[w] < min_stamp) {
            min_stamp = st[w];
            victim = w;
        }
    }

    size_t slot = base_way + (size_t)victim;
    k[victim] = sec_key;
    st[victim] = now;
    memcpy(c->sectors + slot * ENGRAM_SECTOR_BYTES, sector_4k, ENGRAM_SECTOR_BYTES);
    pthread_mutex_unlock(lk);
}

/* ============================================================================
 * Fast Monotonic Sort (Insertion Sort for small, 4-pass LSD Radix for bursts)
 * ============================================================================ */

static void sort_misses_by_row(miss_entry_t *arr, miss_entry_t *tmp, size_t n) {
    if (n <= 1) return;
    if (n <= 64) {
        for (size_t i = 1; i < n; ++i) {
            miss_entry_t key = arr[i];
            size_t j = i;
            while (j > 0 && arr[j - 1].local_row > key.local_row) {
                arr[j] = arr[j - 1];
                --j;
            }
            arr[j] = key;
        }
        return;
    }

    /* 4-pass 8-bit LSD radix sort on uint32_t local_row */
    miss_entry_t *src = arr;
    miss_entry_t *dst = tmp;
    for (int shift = 0; shift < 32; shift += 8) {
        uint32_t counts[256] = {0};
        for (size_t i = 0; i < n; ++i) {
            counts[(src[i].local_row >> shift) & 0xFFU]++;
        }
        /* Skip pass if all entries share the same byte */
        int skip = 0;
        for (int b = 0; b < 256; ++b) {
            if (counts[b] == n) { skip = 1; break; }
        }
        if (skip) continue;

        uint32_t pos = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t c = counts[b];
            counts[b] = pos;
            pos += c;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t b = (src[i].local_row >> shift) & 0xFFU;
            dst[counts[b]++] = src[i];
        }
        miss_entry_t *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != arr) {
        memcpy(arr, src, n * sizeof(miss_entry_t));
    }
}

/* ============================================================================
 * Per-Ring Parallel io_uring Execution (Weight + Scale Coalesced Submission)
 * ============================================================================ */

static int ring_execute_slice(engram_engine_t *eng, int ring_idx) {
    engram_ring_t *r = &eng->rings[ring_idx];
    const engram_layer_t *layer = eng->cur_layer;
    int active = eng->cur_active_rings;

    /* Partition uniq_w and uniq_s contiguously across active rings */
    size_t w_total = eng->cur_n_uniq_w;
    size_t w_start = (w_total * (size_t)ring_idx) / (size_t)active;
    size_t w_end   = (w_total * (size_t)(ring_idx + 1)) / (size_t)active;

    size_t s_total = eng->cur_n_uniq_s;
    size_t s_start = (s_total * (size_t)ring_idx) / (size_t)active;
    size_t s_end   = (s_total * (size_t)(ring_idx + 1)) / (size_t)active;

    size_t n_w = w_end - w_start;
    size_t n_s = s_end - s_start;
    size_t total_ops = n_w + n_s;
    if (total_ops == 0) return 0;

    /* Initialize DMA slot free-stack */
    uint32_t max_inflight = r->sq_entries;
    if (max_inflight > 256U) max_inflight = 256U; /* M0 sweet spot: QD=128..256/ring */
    for (uint32_t i = 0; i < max_inflight; ++i) {
        r->free_slots[i] = (uint16_t)(max_inflight - 1U - i);
    }
    uint32_t free_top = max_inflight;

    uint32_t sq_mask = *r->sq_ring_mask;
    uint32_t cq_mask = *r->cq_ring_mask;

    size_t next_s = s_start;
    size_t next_w = w_start;
    size_t inflight = 0;
    size_t completed = 0;
    int first_err = 0;

    /* Submit scale sectors & weight sectors together in coalesced io_uring batches */
    while (completed < total_ops) {
        uint32_t sq_tail = __atomic_load_n(r->sq_tail, __ATOMIC_RELAXED);
        uint32_t sq_head = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
        uint32_t submitted_now = 0;

        while (free_top > 0 &&
               (sq_tail - sq_head) < r->sq_entries &&
               (next_s < s_end || next_w < w_end)) {
            uint16_t slot = r->free_slots[--free_top];
            uint32_t sq_idx = sq_tail & sq_mask;
            struct io_uring_sqe *sqe = &r->sqes[sq_idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->addr   = (uint64_t)(uintptr_t)(r->dma_buf + (size_t)slot * ENGRAM_SECTOR_BYTES);
            sqe->len    = ENGRAM_SECTOR_BYTES;
            sqe->user_data = (uint64_t)slot;

            if (next_s < s_end) {
                sqe->fd  = layer->scales_fd;
                sqe->off = eng->cur_uniq_s[next_s].sector_idx * ENGRAM_SECTOR_BYTES;
                r->slot_item_idx[slot] = (uint32_t)next_s;
                r->slot_is_scale[slot] = 1;
                next_s++;
            } else {
                sqe->fd  = layer->weights_fd;
                sqe->off = eng->cur_uniq_w[next_w].sector_idx * ENGRAM_SECTOR_BYTES;
                r->slot_item_idx[slot] = (uint32_t)next_w;
                r->slot_is_scale[slot] = 0;
                next_w++;
            }
            sq_tail++;
            inflight++;
            submitted_now++;
        }

        if (submitted_now > 0) {
            __atomic_store_n(r->sq_tail, sq_tail, __ATOMIC_RELEASE);
        }

        /* Reap completions: wait for at least 1 if more to submit, or all remaining if done submitting */
        uint32_t min_wait = (next_s < s_end || next_w < w_end)
                            ? (inflight >= max_inflight ? 32U : 1U)
                            : (uint32_t)inflight;
        if (min_wait > inflight) min_wait = (uint32_t)inflight;

        int ret;
        do {
            ret = sys_io_uring_enter(r->ring_fd, submitted_now, min_wait,
                                     IORING_ENTER_GETEVENTS);
            if (ret < 0 && errno == EINTR) {
                uint32_t cur_t = __atomic_load_n(r->sq_tail, __ATOMIC_RELAXED);
                uint32_t cur_h = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
                submitted_now = cur_t - cur_h;
                continue;
            }
            break;
        } while (1);

        if (ret < 0) {
            if (first_err == 0) first_err = -errno;
            break;
        }

        /* Drain all ready CQEs */
        uint32_t cq_head = __atomic_load_n(r->cq_head, __ATOMIC_RELAXED);
        uint32_t cq_tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);

        while (cq_head != cq_tail) {
            struct io_uring_cqe *cqe = &r->cqes[cq_head & cq_mask];
            uint16_t slot = (uint16_t)cqe->user_data;
            int32_t res = cqe->res;

            if (res != (int32_t)ENGRAM_SECTOR_BYTES) {
                if (first_err == 0) {
                    first_err = (res < 0) ? res : -EIO;
                }
            } else {
                const uint8_t *dma = r->dma_buf + (size_t)slot * ENGRAM_SECTOR_BYTES;
                uint32_t u_idx = r->slot_item_idx[slot];
                if (r->slot_is_scale[slot]) {
                    const uniq_sector_t *u = &eng->cur_uniq_s[u_idx];
                    uint64_t skey = make_scale_sector_key(
                        (int)(layer - eng->layers), u->sector_idx);
                    scale_cache_insert_locked(&eng->scale_cache, skey, dma);
                    for (uint32_t k = 0; k < u->miss_count; ++k) {
                        const miss_entry_t *m = &eng->cur_miss_s[u->miss_start + k];
                        uint32_t in_sec = m->local_row & ENGRAM_SCALE_ROWS_MASK;
                        memcpy(eng->cur_out_s + (size_t)m->out_idx * ENGRAM_SCALE_ROW_BYTES,
                               dma + (size_t)in_sec * ENGRAM_SCALE_ROW_BYTES,
                               ENGRAM_SCALE_ROW_BYTES);
                    }
                } else {
                    const uniq_sector_t *u = &eng->cur_uniq_w[u_idx];
                    for (uint32_t k = 0; k < u->miss_count; ++k) {
                        const miss_entry_t *m = &eng->cur_miss_w[u->miss_start + k];
                        uint32_t in_sec = m->local_row & ENGRAM_WEIGHT_ROWS_MASK;
                        memcpy(eng->cur_out_w + (size_t)m->out_idx * ENGRAM_WEIGHT_ROW_BYTES,
                               dma + (size_t)in_sec * ENGRAM_WEIGHT_ROW_BYTES,
                               ENGRAM_WEIGHT_ROW_BYTES);
                    }
                }
            }

            r->free_slots[free_top++] = slot;
            cq_head++;
            inflight--;
            completed++;
        }
        __atomic_store_n(r->cq_head, cq_head, __ATOMIC_RELEASE);
    }

    return first_err;
}

static void *helper_ring_thread_fn(void *arg) {
    ring_worker_arg_t *wa = (ring_worker_arg_t *)arg;
    engram_engine_t *eng = wa->eng;
    int ridx = wa->ring_idx;
    uint64_t seen_gen = 0;

    for (;;) {
        /* Fast adaptive atomic spin-wait before sleeping on condvar (<1us fan-out!) */
        uint64_t spin_ns = atomic_load_explicit(&eng->spin_wait_ns, memory_order_relaxed);
        if (spin_ns > 0) {
            uint64_t deadline = monotonic_ns() + spin_ns;
            while (atomic_load_explicit(&eng->fan_gen_atomic, memory_order_acquire) == seen_gen &&
                   !atomic_load_explicit(&eng->shutdown_atomic, memory_order_acquire)) {
                for (int k = 0; k < 32; ++k) cpu_relax();
                if (monotonic_ns() >= deadline) break;
            }
        }

        uint64_t cur_gen = atomic_load_explicit(&eng->fan_gen_atomic, memory_order_acquire);
        if (cur_gen == seen_gen && !atomic_load_explicit(&eng->shutdown_atomic, memory_order_acquire)) {
            pthread_mutex_lock(&eng->fan_mu);
            while (!eng->shutdown && eng->fan_gen == seen_gen) {
                pthread_cond_wait(&eng->fan_start_cv, &eng->fan_mu);
            }
            cur_gen = eng->fan_gen;
            pthread_mutex_unlock(&eng->fan_mu);
        }

        if (atomic_load_explicit(&eng->shutdown_atomic, memory_order_acquire) && cur_gen == seen_gen) {
            break;
        }
        seen_gen = cur_gen;
        int active = eng->cur_active_rings;

        int err = 0;
        if (ridx < active) {
            err = ring_execute_slice(eng, ridx);
        }

        if (err != 0) {
            pthread_mutex_lock(&eng->fan_mu);
            if (eng->fan_err == 0) eng->fan_err = err;
            pthread_mutex_unlock(&eng->fan_mu);
        }
        /* Carbon Directive 3: cache fan_active_helpers BEFORE atomic_fetch_add
         * so the last helper never races with coordinator resetting it on the next request. */
        int target = eng->fan_active_helpers;
        int done = atomic_fetch_add_explicit(&eng->fan_helpers_done_atomic, 1, memory_order_acq_rel) + 1;
        if (done >= target) {
            pthread_mutex_lock(&eng->fan_mu);
            eng->fan_helpers_done = done;
            pthread_cond_signal(&eng->fan_done_cv);
            pthread_mutex_unlock(&eng->fan_mu);
        }
    }
    return NULL;
}

/* ============================================================================
 * Coordinator Request Execution
 * ============================================================================ */

static int ensure_scratch_capacity(engram_engine_t *eng, size_t n_rows) {
    if (n_rows > eng->miss_cap) {
        size_t new_cap = eng->miss_cap ? eng->miss_cap : 4096U;
        while (new_cap < n_rows) new_cap *= 2U;
        miss_entry_t  *mw = (miss_entry_t *)realloc(eng->miss_w,   new_cap * sizeof(miss_entry_t));
        miss_entry_t  *mt = (miss_entry_t *)realloc(eng->miss_tmp, new_cap * sizeof(miss_entry_t));
        uniq_sector_t *uw = (uniq_sector_t *)realloc(eng->uniq_w,  new_cap * sizeof(uniq_sector_t));
        miss_entry_t  *ms = (miss_entry_t *)realloc(eng->miss_s,   new_cap * sizeof(miss_entry_t));
        uniq_sector_t *us = (uniq_sector_t *)realloc(eng->uniq_s,  new_cap * sizeof(uniq_sector_t));
        if (!mw || !mt || !uw || !ms || !us) return -ENOMEM;
        eng->miss_w     = mw;
        eng->miss_tmp   = mt;
        eng->uniq_w     = uw;
        eng->miss_s     = ms;
        eng->uniq_s     = us;
        eng->miss_cap   = new_cap;
        eng->uniq_w_cap = new_cap;
        eng->uniq_s_cap = new_cap;
    }
    return 0;
}

static int execute_request(engram_engine_t *eng, engram_req_t *req) {
    uint64_t t0 = monotonic_ns();
    if (req->layer_idx < 0 || req->layer_idx >= ENGRAM_MAX_LAYERS ||
        !eng->layers[req->layer_idx].registered) {
        return -EINVAL;
    }
    const engram_layer_t *layer = &eng->layers[req->layer_idx];
    const int64_t n_rows = req->n_rows;
    if (n_rows <= 0) {
        req->elapsed_us = (double)(monotonic_ns() - t0) / 1000.0;
        return 0;
    }

    int err = ensure_scratch_capacity(eng, (size_t)n_rows);
    if (err != 0) return err;

    const int64_t part_rows = layer->part_num_embeddings;
    const int64_t v_start   = req->is_global_ids ? layer->vocab_start_idx : 0;
    const int     pin_s     = eng->pin_scales_effective;
    const int     lid       = req->layer_idx;

    size_t n_miss_w = 0;
    size_t n_miss_s = 0;
    uint64_t hits_r = 0, misses_r = 0, inv_r = 0;
    uint64_t hits_s = 0, misses_s = 0;

    /* Step A: Scan requests, handle invalid/DEAD_ID, probe 1 GiB hot-row cache */
    const uint32_t rc_nsets = eng->row_cache.num_sets;
    for (int64_t i = 0; i < n_rows; ++i) {
        if (rc_nsets > 0 && i + 8 < n_rows) {
            int64_t pf_local = (int64_t)req->row_ids[i + 8] - v_start;
            if (pf_local >= 0 && pf_local < part_rows) {
                uint64_t pf_key = make_row_key(lid, (uint32_t)pf_local);
                uint32_t pf_set = fast_range_u32(hash_u64(pf_key), rc_nsets);
                __builtin_prefetch(eng->row_cache.keys + (size_t)pf_set * ENGRAM_ROW_CACHE_WAYS, 0, 1);
            }
        }
        int64_t local = (int64_t)req->row_ids[i] - v_start;
        uint8_t *dst_w = req->out_weights + (size_t)i * ENGRAM_WEIGHT_ROW_BYTES;
        uint8_t *dst_s = req->out_scales  + (size_t)i * ENGRAM_SCALE_ROW_BYTES;

        if (local < 0 || local >= part_rows) {
            memset(dst_w, 0, ENGRAM_WEIGHT_ROW_BYTES);
            memset(dst_s, 0, ENGRAM_SCALE_ROW_BYTES);
            inv_r++;
            continue;
        }

        uint32_t urow = (uint32_t)local;
        uint64_t rkey = make_row_key(lid, urow);
        if (row_cache_lookup(&eng->row_cache, rkey, dst_w, dst_s)) {
            hits_r++;
            continue;
        }

        misses_r++;
        eng->miss_w[n_miss_w].local_row = urow;
        eng->miss_w[n_miss_w].out_idx   = (uint32_t)i;
        n_miss_w++;

        if (pin_s) {
            memcpy(dst_s, layer->scales_ram + (size_t)urow * ENGRAM_SCALE_ROW_BYTES,
                   ENGRAM_SCALE_ROW_BYTES);
            hits_s++;
        } else {
            uint64_t s_sec = (uint64_t)(urow >> ENGRAM_SCALE_ROWS_SHIFT);
            uint64_t skey  = make_scale_sector_key(lid, s_sec);
            if (scale_cache_lookup_unlocked(&eng->scale_cache, skey,
                                            urow & ENGRAM_SCALE_ROWS_MASK, dst_s)) {
                hits_s++;
            } else {
                misses_s++;
                eng->miss_s[n_miss_s].local_row = urow;
                eng->miss_s[n_miss_s].out_idx   = (uint32_t)i;
                n_miss_s++;
            }
        }
    }

    /* Step B: Monotonic sort by local_row (auto-sorts 4K sectors!) & deduplicate */
    size_t n_uniq_w = 0;
    if (n_miss_w > 0) {
        sort_misses_by_row(eng->miss_w, eng->miss_tmp, n_miss_w);
        uint64_t prev_sec = UINT64_MAX;
        for (size_t i = 0; i < n_miss_w; ++i) {
            uint64_t sec = (uint64_t)(eng->miss_w[i].local_row >> ENGRAM_WEIGHT_ROWS_SHIFT);
            if (sec != prev_sec) {
                eng->uniq_w[n_uniq_w].sector_idx = sec;
                eng->uniq_w[n_uniq_w].miss_start = (uint32_t)i;
                eng->uniq_w[n_uniq_w].miss_count = 1U;
                n_uniq_w++;
                prev_sec = sec;
            } else {
                eng->uniq_w[n_uniq_w - 1].miss_count++;
            }
        }
    }

    size_t n_uniq_s = 0;
    if (n_miss_s > 0) {
        sort_misses_by_row(eng->miss_s, eng->miss_tmp, n_miss_s);
        uint64_t prev_sec = UINT64_MAX;
        for (size_t i = 0; i < n_miss_s; ++i) {
            uint64_t sec = (uint64_t)(eng->miss_s[i].local_row >> ENGRAM_SCALE_ROWS_SHIFT);
            if (sec != prev_sec) {
                eng->uniq_s[n_uniq_s].sector_idx = sec;
                eng->uniq_s[n_uniq_s].miss_start = (uint32_t)i;
                eng->uniq_s[n_uniq_s].miss_count = 1U;
                n_uniq_s++;
                prev_sec = sec;
            } else {
                eng->uniq_s[n_uniq_s - 1].miss_count++;
            }
        }
    }

    /* Step C: Multi-ring io_uring O_DIRECT submission & completion */
    int io_err = 0;
    size_t total_uniq = n_uniq_w + n_uniq_s;
    if (total_uniq > 0) {
        int active_rings = 1;
        if (eng->num_rings > 1) {
            if (total_uniq > 128U) {
                active_rings = eng->num_rings;
            } else if (total_uniq > 48U) {
                active_rings = (eng->num_rings >= 2) ? 2 : 1;
            }
        }
        if ((size_t)active_rings > total_uniq) active_rings = (int)total_uniq;

        eng->cur_layer        = layer;
        eng->cur_out_w        = req->out_weights;
        eng->cur_out_s        = req->out_scales;
        eng->cur_miss_w       = eng->miss_w;
        eng->cur_uniq_w       = eng->uniq_w;
        eng->cur_n_uniq_w     = n_uniq_w;
        eng->cur_miss_s       = eng->miss_s;
        eng->cur_uniq_s       = eng->uniq_s;
        eng->cur_n_uniq_s     = n_uniq_s;
        eng->cur_active_rings = active_rings;

        if (active_rings == 1) {
            io_err = ring_execute_slice(eng, 0);
        } else {
            eng->fan_active_helpers = eng->num_rings - 1;
            eng->fan_helpers_done   = 0;
            eng->fan_err            = 0;
            atomic_store_explicit(&eng->fan_helpers_done_atomic, 0, memory_order_release);

            pthread_mutex_lock(&eng->fan_mu);
            eng->fan_gen++;
            atomic_store_explicit(&eng->fan_gen_atomic, eng->fan_gen, memory_order_release);
            pthread_cond_broadcast(&eng->fan_start_cv);
            pthread_mutex_unlock(&eng->fan_mu);

            int err0 = ring_execute_slice(eng, 0);

            /* Brief atomic spin before cond_wait to avoid wakeup jitter on coordinator */
            uint64_t spin_end = monotonic_ns() + 500000ULL;
            while (atomic_load_explicit(&eng->fan_helpers_done_atomic, memory_order_acquire) <
                   eng->fan_active_helpers) {
                cpu_relax();
                if (monotonic_ns() >= spin_end) break;
            }
            if (atomic_load_explicit(&eng->fan_helpers_done_atomic, memory_order_acquire) <
                eng->fan_active_helpers) {
                pthread_mutex_lock(&eng->fan_mu);
                while (atomic_load_explicit(&eng->fan_helpers_done_atomic, memory_order_acquire) <
                       eng->fan_active_helpers) {
                    pthread_cond_wait(&eng->fan_done_cv, &eng->fan_mu);
                }
                pthread_mutex_unlock(&eng->fan_mu);
            }
            io_err = (err0 != 0) ? err0 : eng->fan_err;
        }

        atomic_store_explicit(&eng->last_nvme_io_ns, monotonic_ns(), memory_order_release);
    }

    /* Step D: Populate 1 GiB hot-row cache (deduped via sorted miss_w, prefill-thrash safe) */
    if (io_err == 0 && n_miss_w > 0 && eng->row_cache.num_sets > 0) {
        if (n_rows >= 4096) {
            /* Prefill burst admission filter: only admit rows that occur >= 2 times in the
             * burst (protects hot decode rows & eliminates ~100ms wasted cache writes on one-offs!) */
            size_t i = 0;
            while (i < n_miss_w) {
                uint32_t r_id = eng->miss_w[i].local_row;
                size_t j = i + 1;
                while (j < n_miss_w && eng->miss_w[j].local_row == r_id) ++j;
                if (j - i >= 2U) {
                    uint32_t idx = eng->miss_w[i].out_idx;
                    row_cache_insert(
                        &eng->row_cache,
                        make_row_key(lid, r_id),
                        req->out_weights + (size_t)idx * ENGRAM_WEIGHT_ROW_BYTES,
                        req->out_scales  + (size_t)idx * ENGRAM_SCALE_ROW_BYTES,
                        1U);
                }
                i = j;
            }
        } else {
            uint32_t prev_row = UINT32_MAX;
            for (size_t i = 0; i < n_miss_w; ++i) {
                uint32_t r_id = eng->miss_w[i].local_row;
                if (r_id == prev_row) continue;
                prev_row = r_id;
                uint32_t idx = eng->miss_w[i].out_idx;
                row_cache_insert(
                    &eng->row_cache,
                    make_row_key(lid, r_id),
                    req->out_weights + (size_t)idx * ENGRAM_WEIGHT_ROW_BYTES,
                    req->out_scales  + (size_t)idx * ENGRAM_SCALE_ROW_BYTES,
                    1U);
            }
        }
    }

    double elapsed_us = (double)(monotonic_ns() - t0) / 1000.0;
    req->elapsed_us = elapsed_us;

    eng->total_rows_requested     += (uint64_t)n_rows;
    eng->invalid_rows_zeroed      += inv_r;
    eng->row_cache_hits           += hits_r;
    eng->row_cache_misses         += misses_r;
    eng->scale_cache_hits         += hits_s;
    eng->scale_cache_misses       += misses_s;
    eng->weight_nvme_reads        += (uint64_t)n_uniq_w;
    eng->scale_nvme_reads         += (uint64_t)n_uniq_s;
    eng->dedup_saved_weight_reads += (uint64_t)(n_miss_w - n_uniq_w);
    eng->dedup_saved_scale_reads  += (uint64_t)(n_miss_s - n_uniq_s);
    eng->total_requests++;
    eng->last_request_us = elapsed_us;

    return io_err;
}

static void *coordinator_thread_fn(void *arg) {
    engram_engine_t *eng = (engram_engine_t *)arg;

    for (;;) {
        /* Adaptive atomic spin-wait eliminates 150-250us kernel futex wakeup tax during active decode */
        uint64_t spin_ns = atomic_load_explicit(&eng->spin_wait_ns, memory_order_relaxed);
        if (spin_ns > 0 &&
            atomic_load_explicit(&eng->queued_atomic, memory_order_acquire) == 0 &&
            !atomic_load_explicit(&eng->shutdown_atomic, memory_order_acquire)) {
            uint64_t deadline = monotonic_ns() + spin_ns;
            while (atomic_load_explicit(&eng->queued_atomic, memory_order_acquire) == 0 &&
                   !atomic_load_explicit(&eng->shutdown_atomic, memory_order_acquire)) {
                for (int k = 0; k < 32; ++k) cpu_relax();
                if (monotonic_ns() >= deadline) break;
            }
        }

        int slot = -1;
        pthread_mutex_lock(&eng->req_mu);
        while (!eng->shutdown && eng->high_count == 0 && eng->low_count == 0) {
            pthread_cond_wait(&eng->req_cv, &eng->req_mu);
        }
        if (eng->shutdown && eng->high_count == 0 && eng->low_count == 0) {
            pthread_mutex_unlock(&eng->req_mu);
            break;
        }
        /* Strictly prioritize HIGH (Layer 1, 0.6ms) before LOW (Layer 14, 8.5ms) */
        if (eng->high_count > 0) {
            slot = eng->high_q[eng->high_head];
            eng->high_head = (eng->high_head + 1) % ENGRAM_MAX_REQUESTS;
            eng->high_count--;
        } else {
            slot = eng->low_q[eng->low_head];
            eng->low_head = (eng->low_head + 1) % ENGRAM_MAX_REQUESTS;
            eng->low_count--;
        }
        atomic_fetch_sub_explicit(&eng->queued_atomic, 1, memory_order_release);
        eng->reqs[slot].state = REQ_RUNNING;
        pthread_mutex_unlock(&eng->req_mu);

        int st = execute_request(eng, &eng->reqs[slot]);

        pthread_mutex_lock(&eng->req_mu);
        eng->reqs[slot].status = st;
        eng->reqs[slot].state  = REQ_DONE;
        pthread_cond_broadcast(&eng->done_cv);
        pthread_mutex_unlock(&eng->req_mu);
    }
    return NULL;
}

/* ============================================================================
 * Active-Inference NVMe APST Keepalive Thread
 * ============================================================================ */

static void *keepalive_thread_fn(void *arg) {
    engram_engine_t *eng = (engram_engine_t *)arg;

    for (;;) {
        pthread_mutex_lock(&eng->ka_mu);
        while (!eng->shutdown && eng->keepalive_interval_ms <= 0) {
            pthread_cond_wait(&eng->ka_cv, &eng->ka_mu);
        }
        if (eng->shutdown) {
            pthread_mutex_unlock(&eng->ka_mu);
            break;
        }
        int interval_ms = eng->keepalive_interval_ms;
        uint64_t now_pre = monotonic_ns();
        uint64_t last_req_pre = atomic_load_explicit(&eng->last_real_request_ns, memory_order_acquire);
        uint64_t win_ns_pre = atomic_load_explicit(&eng->keepalive_active_window_ns, memory_order_acquire);
        int idle_sleep_ms = interval_ms;
        if (last_req_pre == 0ULL || now_pre < last_req_pre || (now_pre - last_req_pre) > win_ns_pre) {
            /* Idle overnight server: sleep quietly (250ms) until a real request wakes ka_cv */
            idle_sleep_ms = (interval_ms < 250) ? 250 : interval_ms;
        }
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec  += idle_sleep_ms / 1000;
        ts.tv_nsec += (long)(idle_sleep_ms % 1000) * 1000000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&eng->ka_cv, &eng->ka_mu, &ts);
        int is_shut = eng->shutdown;
        interval_ms = eng->keepalive_interval_ms;
        pthread_mutex_unlock(&eng->ka_mu);

        if (is_shut) break;
        if (interval_ms <= 0) continue;

        /* Carbon Directive 3: Active-inference 5-second window guard.
         * When idle beyond keepalive_active_window_ns, issue 0 background SSD reads. */
        uint64_t now = monotonic_ns();
        uint64_t last_req = atomic_load_explicit(&eng->last_real_request_ns, memory_order_acquire);
        uint64_t win_ns = atomic_load_explicit(&eng->keepalive_active_window_ns, memory_order_acquire);
        if (last_req == 0ULL || now < last_req || (now - last_req) > win_ns) {
            continue;
        }

        /* Find first registered layer fd */
        int target_fd = -1;
        for (int i = 0; i < ENGRAM_MAX_LAYERS; ++i) {
            if (eng->layers[i].registered && eng->layers[i].weights_fd >= 0) {
                target_fd = eng->layers[i].weights_fd;
                break;
            }
        }
        if (target_fd < 0) continue;

        uint64_t last = atomic_load_explicit(&eng->last_nvme_io_ns, memory_order_acquire);
        uint64_t thresh_ns = (uint64_t)interval_ms * 1000000ULL;
        if (now > last && (now - last) >= thresh_ns) {
            ssize_t r = pread(target_fd, eng->ka_buf, ENGRAM_SECTOR_BYTES, 0);
            if (r == (ssize_t)ENGRAM_SECTOR_BYTES) {
                atomic_store_explicit(&eng->last_nvme_io_ns, monotonic_ns(), memory_order_release);
                atomic_fetch_add_explicit(&eng->keepalive_pings, 1, memory_order_relaxed);
            }
        }
    }
    return NULL;
}

/* ============================================================================
 * Public C API
 * ============================================================================ */

engram_engine_t *engram_create(
    int      num_rings,
    int      ring_entries,
    uint64_t row_cache_bytes,
    int      pin_scales_mode,
    uint64_t scale_cache_bytes,
    uint64_t min_free_ram_bytes,
    int      keepalive_interval_ms
) {
    if (num_rings < 1) num_rings = 1;
    if (num_rings > ENGRAM_MAX_RINGS) num_rings = ENGRAM_MAX_RINGS;
    if (ring_entries < 64) ring_entries = 64;
    if (ring_entries > 1024) ring_entries = 1024;

    engram_engine_t *eng = (engram_engine_t *)calloc(1, sizeof(engram_engine_t));
    if (!eng) return NULL;

    eng->num_rings                = num_rings;
    eng->ring_entries             = ring_entries;
    eng->pin_scales_mode          = pin_scales_mode;
    eng->pin_scales_effective     = (pin_scales_mode == 1) ? 1 : 0;
    eng->scale_cache_target_bytes = scale_cache_bytes;
    eng->min_free_ram_bytes       = min_free_ram_bytes;
    eng->keepalive_interval_ms    = keepalive_interval_ms;
    eng->next_req_id              = 1;
    atomic_init(&eng->last_nvme_io_ns, monotonic_ns());
    atomic_init(&eng->last_real_request_ns, 0ULL);
    atomic_init(&eng->keepalive_active_window_ns, ENGRAM_KEEPALIVE_ACTIVE_WINDOW_NS);
    atomic_init(&eng->keepalive_pings, 0);
    atomic_init(&eng->queued_atomic, 0);
    atomic_init(&eng->shutdown_atomic, 0);
    atomic_init(&eng->spin_wait_ns, 30000000ULL); /* 30ms active-decode spin; 0% CPU when idle */
    atomic_init(&eng->fan_gen_atomic, 0);
    atomic_init(&eng->fan_helpers_done_atomic, 0);

    for (int i = 0; i < ENGRAM_MAX_LAYERS; ++i) {
        eng->layers[i].weights_fd = -1;
        eng->layers[i].scales_fd  = -1;
    }
    for (int i = 0; i < ENGRAM_MAX_RINGS; ++i) {
        eng->rings[i].ring_fd = -1;
    }

    if (posix_memalign((void **)&eng->ka_buf, ENGRAM_SECTOR_BYTES, ENGRAM_SECTOR_BYTES) != 0) {
        free(eng);
        return NULL;
    }

    for (int i = 0; i < num_rings; ++i) {
        if (ring_init(&eng->rings[i], (uint32_t)ring_entries) != 0) {
            for (int j = 0; j < i; ++j) ring_destroy(&eng->rings[j]);
            free(eng->ka_buf);
            free(eng);
            return NULL;
        }
    }

    if (row_cache_init(&eng->row_cache, row_cache_bytes) != 0) {
        for (int i = 0; i < num_rings; ++i) ring_destroy(&eng->rings[i]);
        free(eng->ka_buf);
        free(eng);
        return NULL;
    }

    /* If pin_scales_mode == 0 explicitly, initialize 128 MiB scale cache right away;
     * if auto (-1), defer resolution until first engram_add_layer() knows scale file size. */
    if (pin_scales_mode == 0) {
        eng->scales_resolved = 1;
        eng->pin_scales_effective = 0;
        if (scale_cache_init(&eng->scale_cache, scale_cache_bytes) != 0) {
            row_cache_destroy(&eng->row_cache);
            for (int i = 0; i < num_rings; ++i) ring_destroy(&eng->rings[i]);
            free(eng->ka_buf);
            free(eng);
            return NULL;
        }
    } else if (pin_scales_mode == 1) {
        eng->scales_resolved = 1;
        eng->pin_scales_effective = 1;
    }

    pthread_mutex_init(&eng->req_mu, NULL);
    pthread_cond_init(&eng->req_cv, NULL);
    pthread_cond_init(&eng->done_cv, NULL);
    pthread_mutex_init(&eng->fan_mu, NULL);
    pthread_cond_init(&eng->fan_start_cv, NULL);
    pthread_cond_init(&eng->fan_done_cv, NULL);
    pthread_mutex_init(&eng->ka_mu, NULL);
    pthread_cond_init(&eng->ka_cv, NULL);

    /* Launch helper ring threads (1 .. num_rings - 1) */
    for (int i = 1; i < num_rings; ++i) {
        eng->helper_args[i].eng      = eng;
        eng->helper_args[i].ring_idx = i;
        pthread_create(&eng->helper_args[i].thread, NULL,
                       helper_ring_thread_fn, &eng->helper_args[i]);
    }
    pthread_create(&eng->coord_thread, NULL, coordinator_thread_fn, eng);
    pthread_create(&eng->keepalive_thread, NULL, keepalive_thread_fn, eng);
    return eng;
}

void engram_destroy(engram_engine_t *eng) {
    if (!eng) return;

    pthread_mutex_lock(&eng->req_mu);
    pthread_mutex_lock(&eng->fan_mu);
    pthread_mutex_lock(&eng->ka_mu);
    eng->shutdown = 1;
    atomic_store_explicit(&eng->shutdown_atomic, 1, memory_order_release);
    pthread_cond_broadcast(&eng->req_cv);
    pthread_cond_broadcast(&eng->fan_start_cv);
    pthread_cond_broadcast(&eng->ka_cv);
    pthread_mutex_unlock(&eng->ka_mu);
    pthread_mutex_unlock(&eng->fan_mu);
    pthread_mutex_unlock(&eng->req_mu);

    pthread_join(eng->coord_thread, NULL);
    for (int i = 1; i < eng->num_rings; ++i) {
        pthread_join(eng->helper_args[i].thread, NULL);
    }
    pthread_join(eng->keepalive_thread, NULL);

    for (int i = 0; i < ENGRAM_MAX_LAYERS; ++i) {
        if (eng->layers[i].weights_fd >= 0) close(eng->layers[i].weights_fd);
        if (eng->layers[i].scales_fd >= 0)  close(eng->layers[i].scales_fd);
        if (eng->layers[i].scales_ram)      free(eng->layers[i].scales_ram);
    }
    for (int i = 0; i < eng->num_rings; ++i) {
        ring_destroy(&eng->rings[i]);
    }

    row_cache_destroy(&eng->row_cache);
    scale_cache_destroy(&eng->scale_cache);

    free(eng->miss_w);
    free(eng->miss_tmp);
    free(eng->uniq_w);
    free(eng->miss_s);
    free(eng->uniq_s);
    free(eng->ka_buf);

    pthread_mutex_destroy(&eng->req_mu);
    pthread_cond_destroy(&eng->req_cv);
    pthread_cond_destroy(&eng->done_cv);
    pthread_mutex_destroy(&eng->fan_mu);
    pthread_cond_destroy(&eng->fan_start_cv);
    pthread_cond_destroy(&eng->fan_done_cv);
    pthread_mutex_destroy(&eng->ka_mu);
    pthread_cond_destroy(&eng->ka_cv);
    free(eng);
}

static int odirect_read_full_file(int fd, uint8_t *dst, uint64_t total_bytes) {
    const uint64_t chunk = 16ULL * 1024ULL * 1024ULL; /* 16 MiB aligned chunks */
    uint64_t off = 0;
    while (off < total_bytes) {
        uint64_t n = total_bytes - off;
        if (n > chunk) n = chunk;
        ssize_t r = pread(fd, dst + off, (size_t)n, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if ((uint64_t)r != n) return -EIO;
        off += (uint64_t)r;
    }
    return 0;
}

int engram_add_layer(
    engram_engine_t *eng,
    int              layer_idx,
    const char      *weights_path,
    const char      *scales_path,
    int64_t          part_num_embeddings,
    int64_t          vocab_start_idx,
    int              head_start,
    int              part_n_hash_cols
) {
    if (!eng || !weights_path || !scales_path) return -EINVAL;
    if (layer_idx < 0 || layer_idx >= ENGRAM_MAX_LAYERS) return -EINVAL;
    if (part_num_embeddings <= 0 || eng->layers[layer_idx].registered) return -EINVAL;

    /* Strict O_DIRECT — zero silent fallback to buffered Linux page cache */
    int wfd = open(weights_path, O_RDONLY | O_DIRECT);
    if (wfd < 0) return -errno;
    int sfd = open(scales_path, O_RDONLY | O_DIRECT);
    if (sfd < 0) {
        int e = -errno;
        close(wfd);
        return e;
    }

    struct stat wst, sst;
    if (fstat(wfd, &wst) != 0 || fstat(sfd, &sst) != 0) {
        int e = -errno;
        close(wfd);
        close(sfd);
        return e;
    }

    uint64_t w_sz = (uint64_t)wst.st_size;
    uint64_t s_sz = (uint64_t)sst.st_size;
    uint64_t min_w = (((uint64_t)part_num_embeddings * ENGRAM_WEIGHT_ROW_BYTES) +
                      ENGRAM_SECTOR_BYTES - 1ULL) & ~(uint64_t)(ENGRAM_SECTOR_BYTES - 1ULL);
    uint64_t min_s = (((uint64_t)part_num_embeddings * ENGRAM_SCALE_ROW_BYTES) +
                      ENGRAM_SECTOR_BYTES - 1ULL) & ~(uint64_t)(ENGRAM_SECTOR_BYTES - 1ULL);

    if ((w_sz % ENGRAM_SECTOR_BYTES) != 0 || (s_sz % ENGRAM_SECTOR_BYTES) != 0 ||
        w_sz < min_w || s_sz < min_s) {
        close(wfd);
        close(sfd);
        return -EINVAL;
    }

    /* Resolve ENGRAM_PIN_SCALES=auto on first registered layer (assume 2 Engram layers L1+L14) */
    if (!eng->scales_resolved) {
        uint64_t mem_avail = read_mem_available_bytes();
        uint64_t est_total_scales = s_sz * 2ULL;
        if (mem_avail >= est_total_scales + eng->min_free_ram_bytes) {
            eng->pin_scales_effective = 1;
        } else {
            eng->pin_scales_effective = 0;
            int sc_err = scale_cache_init(&eng->scale_cache, eng->scale_cache_target_bytes);
            if (sc_err != 0) {
                close(wfd);
                close(sfd);
                return sc_err;
            }
        }
        eng->scales_resolved = 1;
    }

    uint8_t *scales_ram = NULL;
    if (eng->pin_scales_effective) {
        if (posix_memalign((void **)&scales_ram, ENGRAM_SECTOR_BYTES, (size_t)s_sz) != 0) {
            close(wfd);
            close(sfd);
            return -ENOMEM;
        }
        madvise(scales_ram, (size_t)s_sz, MADV_HUGEPAGE);
        uint64_t t0 = monotonic_ns();
        int rerr = odirect_read_full_file(sfd, scales_ram, s_sz);
        double ms = (double)(monotonic_ns() - t0) / 1e6;
        if (rerr != 0) {
            free(scales_ram);
            close(wfd);
            close(sfd);
            return rerr;
        }
        close(sfd);
        sfd = -1; /* Scales live 100% in RAM; impossible to issue scale NVMe IOPS */
        eng->scales_pinned_bytes   += s_sz;
        eng->scales_pin_elapsed_ms += ms;
    }

    engram_layer_t *L = &eng->layers[layer_idx];
    L->weights_fd          = wfd;
    L->scales_fd           = sfd;
    L->part_num_embeddings = part_num_embeddings;
    L->vocab_start_idx     = vocab_start_idx;
    L->head_start          = head_start;
    L->part_n_hash_cols    = part_n_hash_cols;
    L->weights_file_bytes  = w_sz;
    L->scales_file_bytes   = s_sz;
    L->scales_ram          = scales_ram;
    L->registered          = 1;
    eng->num_layers++;

    /* Wake keepalive thread if enabled */
    pthread_mutex_lock(&eng->ka_mu);
    pthread_cond_signal(&eng->ka_cv);
    pthread_mutex_unlock(&eng->ka_mu);
    return 0;
}

int64_t engram_prefetch_async(
    engram_engine_t *eng,
    int              layer_idx,
    const int32_t   *row_ids,
    int64_t          n_rows,
    int              is_global_ids,
    int              priority,
    uint8_t         *out_weights,
    uint8_t         *out_scales
) {
    if (!eng || n_rows < 0) return -EINVAL;
    if (n_rows > 0 && (!row_ids || !out_weights || !out_scales)) return -EINVAL;
    if (layer_idx < 0 || layer_idx >= ENGRAM_MAX_LAYERS ||
        !eng->layers[layer_idx].registered) {
        return -EINVAL;
    }

    /* Record real inference request timestamp for active-inference APST keepalive window */
    uint64_t req_now = monotonic_ns();
    uint64_t prev_req = atomic_exchange_explicit(&eng->last_real_request_ns, req_now, memory_order_release);
    uint64_t win_ns = atomic_load_explicit(&eng->keepalive_active_window_ns, memory_order_relaxed);
    if (eng->keepalive_interval_ms > 0 &&
        (prev_req == 0ULL || (req_now > prev_req && (req_now - prev_req) > win_ns))) {
        /* Transitioning from idle -> active: wake keepalive thread promptly */
        pthread_mutex_lock(&eng->ka_mu);
        pthread_cond_signal(&eng->ka_cv);
        pthread_mutex_unlock(&eng->ka_mu);
    }

    pthread_mutex_lock(&eng->req_mu);
    int slot = -1;
    for (int i = 0; i < ENGRAM_MAX_REQUESTS; ++i) {
        if (eng->reqs[i].state == REQ_FREE) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&eng->req_mu);
        return -EAGAIN;
    }

    int64_t rid = eng->next_req_id++;
    engram_req_t *r = &eng->reqs[slot];
    r->req_id        = rid;
    r->state         = REQ_QUEUED;
    r->layer_idx     = layer_idx;
    r->row_ids       = row_ids;
    r->n_rows        = n_rows;
    r->is_global_ids = is_global_ids ? 1 : 0;
    r->priority      = priority ? 1 : 0;
    r->out_weights   = out_weights;
    r->out_scales    = out_scales;
    r->status        = 0;
    r->elapsed_us    = 0.0;

    if (r->priority) {
        eng->high_q[eng->high_tail] = slot;
        eng->high_tail = (eng->high_tail + 1) % ENGRAM_MAX_REQUESTS;
        eng->high_count++;
    } else {
        eng->low_q[eng->low_tail] = slot;
        eng->low_tail = (eng->low_tail + 1) % ENGRAM_MAX_REQUESTS;
        eng->low_count++;
    }
    atomic_fetch_add_explicit(&eng->queued_atomic, 1, memory_order_release);
    pthread_cond_signal(&eng->req_cv);
    pthread_mutex_unlock(&eng->req_mu);
    return rid;
}

int engram_poll_request(engram_engine_t *eng, int64_t req_id) {
    if (!eng || req_id <= 0) return -EINVAL;
    pthread_mutex_lock(&eng->req_mu);
    for (int i = 0; i < ENGRAM_MAX_REQUESTS; ++i) {
        if (eng->reqs[i].req_id == req_id && eng->reqs[i].state != REQ_FREE) {
            int done = (eng->reqs[i].state == REQ_DONE) ? 1 : 0;
            pthread_mutex_unlock(&eng->req_mu);
            return done;
        }
    }
    pthread_mutex_unlock(&eng->req_mu);
    return -ENOENT;
}

int engram_wait_request(engram_engine_t *eng, int64_t req_id, double *out_elapsed_us) {
    if (!eng || req_id <= 0) return -EINVAL;
    pthread_mutex_lock(&eng->req_mu);
    int slot = -1;
    for (int i = 0; i < ENGRAM_MAX_REQUESTS; ++i) {
        if (eng->reqs[i].req_id == req_id && eng->reqs[i].state != REQ_FREE) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&eng->req_mu);
        return -ENOENT;
    }
    while (eng->reqs[slot].state != REQ_DONE) {
        pthread_cond_wait(&eng->done_cv, &eng->req_mu);
    }
    int status = eng->reqs[slot].status;
    if (out_elapsed_us) *out_elapsed_us = eng->reqs[slot].elapsed_us;
    eng->reqs[slot].state  = REQ_FREE;
    eng->reqs[slot].req_id = 0;
    pthread_mutex_unlock(&eng->req_mu);
    return status;
}

int engram_lookup_sync(
    engram_engine_t *eng,
    int              layer_idx,
    const int32_t   *row_ids,
    int64_t          n_rows,
    int              is_global_ids,
    uint8_t         *out_weights,
    uint8_t         *out_scales,
    double          *out_elapsed_us
) {
    int64_t rid = engram_prefetch_async(eng, layer_idx, row_ids, n_rows,
                                        is_global_ids, 1, out_weights, out_scales);
    if (rid < 0) return (int)rid;
    return engram_wait_request(eng, rid, out_elapsed_us);
}

int engram_set_keepalive(engram_engine_t *eng, int interval_ms) {
    if (!eng || interval_ms < 0) return -EINVAL;
    pthread_mutex_lock(&eng->ka_mu);
    eng->keepalive_interval_ms = interval_ms;
    pthread_cond_signal(&eng->ka_cv);
    pthread_mutex_unlock(&eng->ka_mu);
    return 0;
}

int engram_set_keepalive_window_ms(engram_engine_t *eng, uint64_t window_ms) {
    if (!eng) return -EINVAL;
    atomic_store_explicit(&eng->keepalive_active_window_ns, window_ms * 1000000ULL, memory_order_release);
    pthread_mutex_lock(&eng->ka_mu);
    pthread_cond_signal(&eng->ka_cv);
    pthread_mutex_unlock(&eng->ka_mu);
    return 0;
}

int engram_set_spin_us(engram_engine_t *eng, uint64_t spin_us) {
    if (!eng) return -EINVAL;
    atomic_store_explicit(&eng->spin_wait_ns, spin_us * 1000ULL, memory_order_release);
    return 0;
}

void engram_reset_caches(engram_engine_t *eng) {
    if (!eng) return;
    /* Wait until coordinator is idle by taking req_mu */
    pthread_mutex_lock(&eng->req_mu);
    while (eng->high_count > 0 || eng->low_count > 0) {
        pthread_cond_wait(&eng->done_cv, &eng->req_mu);
    }
    int running = 1;
    while (running) {
        running = 0;
        for (int i = 0; i < ENGRAM_MAX_REQUESTS; ++i) {
            if (eng->reqs[i].state == REQ_RUNNING) { running = 1; break; }
        }
        if (running) pthread_cond_wait(&eng->done_cv, &eng->req_mu);
    }
    row_cache_reset(&eng->row_cache);
    scale_cache_reset(&eng->scale_cache);
    pthread_mutex_unlock(&eng->req_mu);
}

void engram_reset_stats(engram_engine_t *eng) {
    if (!eng) return;
    pthread_mutex_lock(&eng->req_mu);
    eng->total_rows_requested     = 0;
    eng->invalid_rows_zeroed      = 0;
    eng->row_cache_hits           = 0;
    eng->row_cache_misses         = 0;
    eng->scale_cache_hits         = 0;
    eng->scale_cache_misses       = 0;
    eng->weight_nvme_reads        = 0;
    eng->scale_nvme_reads         = 0;
    eng->dedup_saved_weight_reads = 0;
    eng->dedup_saved_scale_reads  = 0;
    eng->total_requests           = 0;
    eng->last_request_us          = 0.0;
    atomic_store_explicit(&eng->keepalive_pings, 0, memory_order_relaxed);
    pthread_mutex_unlock(&eng->req_mu);
}

void engram_get_stats(engram_engine_t *eng, engram_stats_t *out) {
    if (!eng || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&eng->req_mu);
    out->num_rings                    = eng->num_rings;
    out->ring_entries                 = eng->ring_entries;
    out->pin_scales_effective         = eng->pin_scales_effective;
    out->row_cache_mlocked            = eng->row_cache.mlocked;
    out->keepalive_interval_ms        = eng->keepalive_interval_ms;
    out->num_layers                   = eng->num_layers;
    out->row_cache_bytes              = eng->row_cache.total_bytes;
    out->row_cache_capacity_rows      = eng->row_cache.capacity_rows;
    out->scale_cache_bytes            = eng->scale_cache.total_bytes;
    out->scale_cache_capacity_sectors = eng->scale_cache.capacity_sectors;
    out->scales_pinned_bytes          = eng->scales_pinned_bytes;
    out->scales_pin_elapsed_ms        = eng->scales_pin_elapsed_ms;
    out->total_rows_requested         = eng->total_rows_requested;
    out->invalid_rows_zeroed          = eng->invalid_rows_zeroed;
    out->row_cache_hits               = eng->row_cache_hits;
    out->row_cache_misses             = eng->row_cache_misses;
    out->scale_cache_hits             = eng->scale_cache_hits;
    out->scale_cache_misses           = eng->scale_cache_misses;
    out->weight_nvme_reads            = eng->weight_nvme_reads;
    out->scale_nvme_reads             = eng->scale_nvme_reads;
    out->dedup_saved_weight_reads     = eng->dedup_saved_weight_reads;
    out->dedup_saved_scale_reads      = eng->dedup_saved_scale_reads;
    out->keepalive_pings              = atomic_load_explicit(&eng->keepalive_pings, memory_order_relaxed);
    out->total_requests               = eng->total_requests;
    out->last_request_us              = eng->last_request_us;
    pthread_mutex_unlock(&eng->req_mu);
}

/* ============================================================================
 * Carbon Directive 1: Bit-Exact C11 2/3/4-Gram Hasher (Matches _hash_ids_kernel)
 * ============================================================================ */

int engram_hash_ids_cpu(
    const int32_t *input_ids,
    const int32_t *token_map,
    int32_t        raw_vocab_size,
    const uint8_t *dead_mask,
    const int64_t *positions,
    const int32_t *query_start_loc,
    int32_t        num_query_rows,
    const int64_t *multipliers,
    const int64_t *primes,
    const int64_t *offsets,
    const int32_t *lookback_token_ids,
    const uint8_t *lookback_dead_mask,
    int32_t        num_tokens,
    int32_t        num_layers,
    int32_t        max_ngram,
    int32_t        num_heads,
    int32_t        pad_id,
    int32_t        lookback_depth,
    int32_t       *out_global_hashes
) {
    if (num_tokens <= 0) return 0;
    if (!input_ids || !token_map || !dead_mask || !positions || !query_start_loc ||
        !multipliers || !primes || !offsets || !lookback_token_ids ||
        !lookback_dead_mask || !out_global_hashes) {
        return -EINVAL;
    }
    if (num_query_rows <= 0 || num_layers <= 0 || max_ngram < 2 || max_ngram > 16 || num_heads <= 0) {
        return -EINVAL;
    }

    const int32_t n_cols = (max_ngram - 1) * num_heads;

    for (int32_t tok = 0; tok < num_tokens; ++tok) {
        /* Upper-bound binary search in query_start_loc[1..num_query_rows]
         * Exact match to vllm/models/deepseek_v41/common/engram.py:311-324 */
        int32_t lo = 0;
        int32_t hi = num_query_rows;
        while (lo < hi) {
            int32_t mid = (lo + hi) / 2;
            int32_t end = query_start_loc[mid + 1];
            if (tok >= end) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        int32_t req = (lo < num_query_rows - 1) ? lo : (num_query_rows - 1);
        int32_t chunk_idx = query_start_loc[req];
        if (chunk_idx > num_tokens - 1) chunk_idx = num_tokens - 1;
        if (chunk_idx < 0) chunk_idx = 0;

        int64_t chunk_start = positions[chunk_idx];
        int64_t position    = positions[tok];

        /* Pre-resolve shift values (identical across all Engram layers!) */
        int64_t shift_vals[16];
        int blocked = 0;
        for (int32_t shift = 0; shift < max_ngram; ++shift) {
            int64_t lookback = position - (int64_t)shift;
            int in_batch = (lookback >= chunk_start);
            int64_t source;

            if (in_batch) {
                int32_t batch_idx = tok - shift;
                if (batch_idx < 0) batch_idx = 0;
                if (dead_mask[batch_idx]) {
                    source = ENGRAM_DEAD_ID;
                } else {
                    int32_t tid = input_ids[batch_idx];
                    source = (tid >= 0 && tid < raw_vocab_size) ? token_map[tid] : 0;
                }
            } else {
                int64_t col = chunk_start - 1 - lookback;
                int in_window = (col >= 0 && col < (int64_t)lookback_depth);
                if (in_window) {
                    int64_t w_idx = (int64_t)req * (int64_t)lookback_depth + col;
                    int32_t wtok = lookback_token_ids[w_idx];
                    if (wtok >= 0) {
                        if (lookback_dead_mask[w_idx]) {
                            source = ENGRAM_DEAD_ID;
                        } else {
                            source = (wtok < raw_vocab_size) ? token_map[wtok] : 0;
                        }
                    } else {
                        source = pad_id;
                    }
                } else {
                    source = pad_id;
                }
            }

            if (lookback < 0 || source == ENGRAM_DEAD_ID) {
                blocked = 1;
            }
            shift_vals[shift] = blocked ? (int64_t)pad_id : source;
        }

        /* Compute per-layer rolling XOR hash & prime modulo + offset */
        for (int32_t layer = 0; layer < num_layers; ++layer) {
            const int64_t *l_mults = multipliers + (size_t)layer * (size_t)max_ngram;
            const int64_t *l_prim  = primes      + (size_t)layer * (size_t)n_cols;
            const int64_t *l_off   = offsets     + (size_t)layer * (size_t)n_cols;
            int32_t *out_row = out_global_hashes +
                ((size_t)tok * (size_t)num_layers + (size_t)layer) * (size_t)n_cols;

            int64_t rolling = 0;
            for (int32_t shift = 0; shift < max_ngram; ++shift) {
                rolling ^= shift_vals[shift] * l_mults[shift];
                if (shift > 0) {
                    int32_t col_base = (shift - 1) * num_heads;
                    for (int32_t h = 0; h < num_heads; ++h) {
                        int32_t col = col_base + h;
                        int64_t p = l_prim[col];
                        int64_t o = l_off[col];
                        /* Z3-proved: rolling >= 0 always since 0 <= val*mult <= INT64_MAX */
                        int64_t hashed = (rolling % p) + o;
                        out_row[col] = (int32_t)hashed;
                    }
                }
            }
        }
    }
    return 0;
}

/* Extract [num_tokens, part_n_hash_cols] local row IDs from [num_tokens, num_layers, total_cols] */
int engram_extract_local_rows_cpu(
    const int32_t *global_hashes,
    int32_t        num_tokens,
    int32_t        num_layers,
    int32_t        total_cols,
    int32_t        layer_idx,
    int32_t        head_start,
    int32_t        part_cols,
    int64_t        vocab_start,
    int64_t        part_rows,
    int32_t       *out_local_rows
) {
    if (num_tokens <= 0) return 0;
    if (!global_hashes || !out_local_rows) return -EINVAL;
    for (int32_t t = 0; t < num_tokens; ++t) {
        const int32_t *src = global_hashes +
            ((size_t)t * (size_t)num_layers + (size_t)layer_idx) * (size_t)total_cols;
        int32_t *dst = out_local_rows + (size_t)t * (size_t)part_cols;
        for (int32_t c = 0; c < part_cols; ++c) {
            int32_t h = head_start + c;
            if (h < total_cols) {
                int64_t g = (int64_t)src[h];
                int64_t local = g - vocab_start;
                dst[c] = (local >= 0 && local < part_rows) ? (int32_t)local : -1;
            } else {
                dst[c] = -1;
            }
        }
    }
    return 0;
}
