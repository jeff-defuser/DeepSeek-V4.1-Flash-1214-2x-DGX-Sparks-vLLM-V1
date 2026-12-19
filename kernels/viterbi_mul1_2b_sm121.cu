/*
 * Surgical V3-DSV41 — Clean-Room Apache-2.0 GPU Viterbi 2.0b MUL1 Trellis Quantizer (sm_121a)
 * Copyright 2026 Jeff (@jeff-defuser) and Contributors.
 * Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).
 *
 * Implements Directive M5-3:
 *   - High-occupancy sm_121a native FP16x2 tail-biting Viterbi dynamic-programming
 *     quantizer for EXL3 K=2 (2.0b) MUL1 16x16 trellis tiles directly on GB10 (sm_121a).
 *   - Supports:
 *       * state_bits=14 (16,384 states = exact 4^7 Viterbi, 1024 threads/CTA, 64 KiB SMEM)
 *       * state_bits=10 ( 1,024 states = 4^5 survivor-history Viterbi, 256 threads/CTA, 8 KiB SMEM)
 *       * state_bits= 8 (   256 states = 4^4 survivor-history Viterbi, 64 threads/CTA, 100% SMEM)
 *   - Takes Stage-A 3.0b MUL1 trellis tiles [num_tiles, 48] (uint16) directly on GPU,
 *     unpacks the 256 target weights in exact tile-scan order, solves tail-biting 2.0b
 *     Viterbi DP, and packs optimal 2.0b MUL1 tiles [num_tiles, 32] (uint16) while
 *     preserving Stage-A's LDLQ-calibrated suh & svh vectors!
 */

#include "ptx_sm121_common.cuh"

namespace surgical {

// ============================================================================
// 1. Exact 16,384-State (4^7, STATE_BITS=14) Native FP16x2 Viterbi (1024 thr)
// ============================================================================
// Dynamic SMEM: 2 * 16384 * 2B (64 KiB) + ~1.5 KiB aux = 67,072 B (<= 99 KiB sm_121a).
// 1024 threads/CTA = 32 warps/SM (66.7% occupancy), 4 groups/thread, native half2 math!

__global__ __launch_bounds__(1024, 1)
void viterbi_mul1_2b_exact16384_kernel(
    const uint16_t* __restrict__ trellis_3b,   // [num_tiles, 48] uint16
    uint16_t*       __restrict__ trellis_2b,   // [num_tiles, 32] uint16
    uint8_t*        __restrict__ g_bp_pool,    // [gridDim.x, 256, 4096] uint8 (1 MiB/CTA)
    int64_t num_tiles,
    int32_t warmup_steps
) {
    extern __shared__ uint8_t smem_raw[];
    __half*   cost_a   = reinterpret_cast<__half*>(smem_raw);                 // [16384] = 32 KiB
    __half*   cost_b   = cost_a + 16384;                                      // [16384] = 32 KiB
    __half*   s_target = cost_b + 16384;                                      // [256]   = 512 B
    uint32_t* s_tile3  = reinterpret_cast<uint32_t*>(s_target + 256);         // [24]    = 96 B
    float*    s_wmin   = reinterpret_cast<float*>(s_tile3 + 24);              // [32]    = 128 B
    uint32_t* s_wbest  = reinterpret_cast<uint32_t*>(s_wmin + 32);            // [32]    = 128 B
    uint8_t*  s_sym    = reinterpret_cast<uint8_t*>(s_wbest + 32);            // [256]   = 256 B
    float*    s_pmin   = reinterpret_cast<float*>(s_sym + 256);               // [2]

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int total_steps = 256 + warmup_steps;

    uint8_t* cta_bp = g_bp_pool + (int64_t)blockIdx.x * 256 * 4096;

    for (int64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        if (tid < 24) {
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(trellis_3b + tile * 48);
            s_tile3[tid] = src32[tid];
        }
        __syncthreads();

        if (warp_id == 0) {
            half2 f0_01, f0_23, f1_01, f1_23;
            unpack_mul1_tile_8<3>(s_tile3, lane_id, f0_01, f0_23, f1_01, f1_23);
            half2* dst_h2 = reinterpret_cast<half2*>(s_target + (lane_id << 3));
            dst_h2[0] = f0_01;
            dst_h2[1] = f0_23;
            dst_h2[2] = f1_01;
            dst_h2[3] = f1_23;
        }

        const half2 zero2 = __float2half2_rn(0.0f);
        half2* ca2 = reinterpret_cast<half2*>(cost_a);
        #pragma unroll
        for (int s = tid; s < 8192; s += 1024) {
            ca2[s] = zero2;
        }
        if (tid == 0) s_pmin[0] = 0.0f;
        __syncthreads();

        __half* cur = cost_a;
        __half* nxt = cost_b;

        for (int step = 0; step < total_steps; ++step) {
            const int elem_idx = (step < warmup_steps)
                ? (256 - warmup_steps + step)
                : (step - warmup_steps);
            const half2 wt2 = __half2half2(s_target[elem_idx]);
            const half2 pmin2 = __float2half2_rn(s_pmin[0]);
            const bool write_bp = (step >= warmup_steps);
            uint8_t* bp_row = write_bp ? (cta_bp + (int64_t)(step - warmup_steps) * 4096) : nullptr;
            float local_min = 65504.0f;

            // 4096 groups / 1024 threads = EXACTLY 4 iterations per thread (unroll 1 -> 0 spills!)
            #pragma unroll 1
            for (int iter = 0; iter < 4; ++iter) {
                const int g = tid + (iter << 10);
                const half2 c01 = __hsub2(__halves2half2(cur[g], cur[g + 4096]), pmin2);
                const half2 c23 = __hsub2(__halves2half2(cur[g + 8192], cur[g + 12288]), pmin2);
                const uint32_t s_base = static_cast<uint32_t>(g) << 2;

                uint8_t bp_packed = 0u;
                __half out4[4];

                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const uint32_t sn = s_base | static_cast<uint32_t>(d);
                    half2 e01 = __hsub2(decode_mul1_pair(sn,           sn | 0x4000u), wt2);
                    half2 e23 = __hsub2(decode_mul1_pair(sn | 0x8000u, sn | 0xC000u), wt2);
                    half2 t01 = __hfma2(e01, e01, c01);
                    half2 t23 = __hfma2(e23, e23, c23);

                    float tot0 = __half2float(__low2half(t01));
                    float tot1 = __half2float(__high2half(t01));
                    float tot2 = __half2float(__low2half(t23));
                    float tot3 = __half2float(__high2half(t23));

                    float best = tot0;
                    uint32_t best_q = 0u;
                    if (tot1 < best) { best = tot1; best_q = 1u; }
                    if (tot2 < best) { best = tot2; best_q = 2u; }
                    if (tot3 < best) { best = tot3; best_q = 3u; }

                    out4[d] = __float2half_rn(best);
                    local_min = fminf(local_min, best);
                    bp_packed |= static_cast<uint8_t>(best_q << (d << 1));
                }

                *reinterpret_cast<uint64_t*>(nxt + s_base) = *reinterpret_cast<const uint64_t*>(out4);
                if (write_bp) bp_row[g] = bp_packed;
            }

            // 32-warp CTA min reduction
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_min = fminf(local_min, __shfl_xor_sync(0xFFFFFFFFu, local_min, off));
            }
            if (lane_id == 0) s_wmin[warp_id] = local_min;
            __syncthreads();

            if (warp_id == 0) {
                float v = s_wmin[lane_id];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
                }
                if (lane_id == 0) s_pmin[0] = v;
            }
            __syncthreads();

            __half* tmp = cur; cur = nxt; nxt = tmp;
        }

        // Find best ending state
        uint32_t best_pair = 0xFFFFFFFFu;
        #pragma unroll
        for (int s = tid; s < 16384; s += 1024) {
            uint16_t hbits = *reinterpret_cast<const uint16_t*>(cur + s);
            // Non-negative IEEE FP16 values preserve unsigned integer ordering!
            uint32_t packed = (static_cast<uint32_t>(hbits) << 16) | static_cast<uint32_t>(s);
            if (packed < best_pair) best_pair = packed;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, best_pair, off);
            if (other < best_pair) best_pair = other;
        }
        if (lane_id == 0) s_wbest[warp_id] = best_pair;
        __syncthreads();

        if (warp_id == 0) {
            uint32_t v = s_wbest[lane_id];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                if (other < v) v = other;
            }
            if (lane_id == 0) s_wbest[0] = v & 0x3FFFu;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t st = s_wbest[0];
            for (int i = 255; i >= 0; --i) {
                s_sym[i] = static_cast<uint8_t>(st & 3u);
                const uint32_t g = st >> 2;
                const uint32_t d = st & 3u;
                const uint8_t bp_byte = cta_bp[(int64_t)i * 4096 + g];
                const uint32_t q = (bp_byte >> (d << 1)) & 3u;
                st = (q << 12) | g;
            }
        }
        __syncthreads();

        if (tid < 16) {
            uint32_t w = 0u;
            const int base = tid << 4;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                w |= (static_cast<uint32_t>(s_sym[base + j]) << (30 - (j << 1)));
            }
            reinterpret_cast<uint32_t*>(trellis_2b + tile * 32)[tid] = w;
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. High-Occupancy 1,024-State (4^5, STATE_BITS=10) Native FP16x2 Viterbi
// ============================================================================
// Only 8.9 KiB SMEM/CTA (cost + hist in SMEM; 64 KiB bp in GMEM/L2) -> 6 CTAs/SM (288 CTAs)!
// 256 threads/CTA -> EXACTLY 1 group g per thread (100% thread utilization, 0 loop overhead)!

__global__ __launch_bounds__(256, 6)
void viterbi_mul1_2b_s1024_kernel(
    const uint16_t* __restrict__ trellis_3b,
    uint16_t*       __restrict__ trellis_2b,
    uint8_t*        __restrict__ g_bp_pool,    // [gridDim.x, 256, 256] uint8 (64 KiB/CTA)
    int64_t num_tiles,
    int32_t warmup_steps
) {
    __shared__ __half   cost_a[1024];
    __shared__ __half   cost_b[1024];
    __shared__ uint16_t hist_a[1024];
    __shared__ uint16_t hist_b[1024];
    __shared__ __half   s_target[256];
    __shared__ uint32_t s_tile3[24];
    __shared__ float    s_wmin[8];
    __shared__ uint32_t s_wbest[8];
    __shared__ uint8_t  s_sym[256];
    __shared__ float    s_pmin;

    const int tid = threadIdx.x;  // 0..255 == g (1 group per thread!)
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int total_steps = 256 + warmup_steps;

    uint8_t* cta_bp = g_bp_pool + (int64_t)blockIdx.x * 256 * 256;

    for (int64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        if (tid < 24) {
            s_tile3[tid] = reinterpret_cast<const uint32_t*>(trellis_3b + tile * 48)[tid];
        }
        __syncthreads();

        if (warp_id == 0) {
            half2 f0_01, f0_23, f1_01, f1_23;
            unpack_mul1_tile_8<3>(s_tile3, lane_id, f0_01, f0_23, f1_01, f1_23);
            half2* dst_h2 = reinterpret_cast<half2*>(s_target + (lane_id << 3));
            dst_h2[0] = f0_01; dst_h2[1] = f0_23; dst_h2[2] = f1_01; dst_h2[3] = f1_23;
        }

        const __half zero_h = __float2half_rn(0.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int s = tid + (k << 8);
            cost_a[s] = zero_h;
            hist_a[s] = static_cast<uint16_t>(s);
        }
        if (tid == 0) s_pmin = 0.0f;
        __syncthreads();

        __half*   cur_c = cost_a; __half*   nxt_c = cost_b;
        uint16_t* cur_h = hist_a; uint16_t* nxt_h = hist_b;

        for (int step = 0; step < total_steps; ++step) {
            const int elem_idx = (step < warmup_steps)
                ? (256 - warmup_steps + step)
                : (step - warmup_steps);
            const half2 wt2 = __half2half2(s_target[elem_idx]);
            const half2 pmin2 = __float2half2_rn(s_pmin);
            const bool write_bp = (step >= warmup_steps);

            const int p0 = tid, p1 = tid + 256, p2 = tid + 512, p3 = tid + 768;
            const half2 c01 = __hsub2(__halves2half2(cur_c[p0], cur_c[p1]), pmin2);
            const half2 c23 = __hsub2(__halves2half2(cur_c[p2], cur_c[p3]), pmin2);
            const uint32_t h0 = static_cast<uint32_t>(cur_h[p0]) << 2;
            const uint32_t h1 = static_cast<uint32_t>(cur_h[p1]) << 2;
            const uint32_t h2 = static_cast<uint32_t>(cur_h[p2]) << 2;
            const uint32_t h3 = static_cast<uint32_t>(cur_h[p3]) << 2;

            uint8_t bp_packed = 0u;
            __half out_c[4];
            uint16_t out_h[4];
            float local_min = 65504.0f;

            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const uint32_t ud = static_cast<uint32_t>(d);
                half2 e01 = __hsub2(decode_mul1_pair(h0 | ud, h1 | ud), wt2);
                half2 e23 = __hsub2(decode_mul1_pair(h2 | ud, h3 | ud), wt2);
                half2 t01 = __hfma2(e01, e01, c01);
                half2 t23 = __hfma2(e23, e23, c23);

                __half tot0 = __low2half(t01);
                __half tot1 = __high2half(t01);
                __half tot2 = __low2half(t23);
                __half tot3 = __high2half(t23);

                __half best = tot0;
                uint32_t best_q = 0u;
                uint32_t best_h = (h0 | ud) & 0x3FFFu;
                if (__hlt(tot1, best)) { best = tot1; best_q = 1u; best_h = (h1 | ud) & 0x3FFFu; }
                if (__hlt(tot2, best)) { best = tot2; best_q = 2u; best_h = (h2 | ud) & 0x3FFFu; }
                if (__hlt(tot3, best)) { best = tot3; best_q = 3u; best_h = (h3 | ud) & 0x3FFFu; }

                out_c[d] = best;
                out_h[d] = static_cast<uint16_t>(best_h);
                local_min = fminf(local_min, __half2float(best));
                bp_packed |= static_cast<uint8_t>(best_q << (d << 1));
            }

            const uint32_t s_base = static_cast<uint32_t>(tid) << 2;
            *reinterpret_cast<uint64_t*>(nxt_c + s_base) = *reinterpret_cast<const uint64_t*>(out_c);
            *reinterpret_cast<uint64_t*>(nxt_h + s_base) = *reinterpret_cast<const uint64_t*>(out_h);
            if (write_bp) cta_bp[(step - warmup_steps) * 256 + tid] = bp_packed;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_min = fminf(local_min, __shfl_xor_sync(0xFFFFFFFFu, local_min, off));
            }
            if (lane_id == 0) s_wmin[warp_id] = local_min;
            __syncthreads();

            if (warp_id == 0) {
                float v = (lane_id < 8) ? s_wmin[lane_id] : 65504.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
                }
                if (lane_id == 0) s_pmin = v;
            }
            __syncthreads();

            __half* tc = cur_c; cur_c = nxt_c; nxt_c = tc;
            uint16_t* th = cur_h; cur_h = nxt_h; nxt_h = th;
        }

        uint32_t best_pair = 0xFFFFFFFFu;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int s = tid + (k << 8);
            uint16_t hbits = *reinterpret_cast<const uint16_t*>(cur_c + s);
            uint32_t packed = (static_cast<uint32_t>(hbits) << 16) | static_cast<uint32_t>(s);
            if (packed < best_pair) best_pair = packed;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, best_pair, off);
            if (other < best_pair) best_pair = other;
        }
        if (lane_id == 0) s_wbest[warp_id] = best_pair;
        __syncthreads();

        if (warp_id == 0) {
            uint32_t v = (lane_id < 8) ? s_wbest[lane_id] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                if (other < v) v = other;
            }
            if (lane_id == 0) s_wbest[0] = v & 0x3FFu;
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t st = s_wbest[0];
            for (int i = 255; i >= 0; --i) {
                s_sym[i] = static_cast<uint8_t>(st & 3u);
                const uint32_t g = st >> 2;
                const uint32_t d = st & 3u;
                const uint8_t bp_byte = cta_bp[i * 256 + g];
                const uint32_t q = (bp_byte >> (d << 1)) & 3u;
                st = (q << 8) | g;
            }
        }
        __syncthreads();

        if (tid < 16) {
            uint32_t w = 0u;
            const int base = tid << 4;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                w |= (static_cast<uint32_t>(s_sym[base + j]) << (30 - (j << 1)));
            }
            reinterpret_cast<uint32_t*>(trellis_2b + tile * 32)[tid] = w;
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. Ultra-Fast Warp-Synchronous 256-State (4^4, STATE_BITS=8) Viterbi (64 thr)
// ============================================================================
// 100% in SMEM (19 KiB/CTA -> 4 CTAs/SM = 192 CTAs!), 64 threads = 1 group/thread!

__global__ __launch_bounds__(64, 4)
void viterbi_mul1_2b_s256_kernel(
    const uint16_t* __restrict__ trellis_3b,
    uint16_t*       __restrict__ trellis_2b,
    int64_t num_tiles,
    int32_t warmup_steps
) {
    __shared__ __half   cost_a[256];
    __shared__ __half   cost_b[256];
    __shared__ uint16_t hist_a[256];
    __shared__ uint16_t hist_b[256];
    __shared__ __half   s_target[256];
    __shared__ uint32_t s_tile3[24];
    __shared__ float    s_wmin[2];
    __shared__ uint32_t s_wbest[2];
    __shared__ uint8_t  s_sym[256];
    __shared__ uint8_t  s_bp[256 * 64]; // 16 KiB backpointers 100% in SMEM!
    __shared__ float    s_pmin;

    const int tid = threadIdx.x; // 0..63 == g
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int total_steps = 256 + warmup_steps;

    for (int64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        if (tid < 24) {
            s_tile3[tid] = reinterpret_cast<const uint32_t*>(trellis_3b + tile * 48)[tid];
        }
        __syncthreads();

        if (warp_id == 0) {
            half2 f0_01, f0_23, f1_01, f1_23;
            unpack_mul1_tile_8<3>(s_tile3, lane_id, f0_01, f0_23, f1_01, f1_23);
            half2* dst_h2 = reinterpret_cast<half2*>(s_target + (lane_id << 3));
            dst_h2[0] = f0_01; dst_h2[1] = f0_23; dst_h2[2] = f1_01; dst_h2[3] = f1_23;
        }

        const __half zero_h = __float2half_rn(0.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int s = tid + (k << 6);
            cost_a[s] = zero_h;
            hist_a[s] = static_cast<uint16_t>(s);
        }
        if (tid == 0) s_pmin = 0.0f;
        __syncthreads();

        __half*   cur_c = cost_a; __half*   nxt_c = cost_b;
        uint16_t* cur_h = hist_a; uint16_t* nxt_h = hist_b;

        for (int step = 0; step < total_steps; ++step) {
            const int elem_idx = (step < warmup_steps)
                ? (256 - warmup_steps + step)
                : (step - warmup_steps);
            const half2 wt2 = __half2half2(s_target[elem_idx]);
            const half2 pmin2 = __float2half2_rn(s_pmin);
            const bool write_bp = (step >= warmup_steps);

            const int p0 = tid, p1 = tid + 64, p2 = tid + 128, p3 = tid + 192;
            const half2 c01 = __hsub2(__halves2half2(cur_c[p0], cur_c[p1]), pmin2);
            const half2 c23 = __hsub2(__halves2half2(cur_c[p2], cur_c[p3]), pmin2);
            const uint32_t h0 = static_cast<uint32_t>(cur_h[p0]) << 2;
            const uint32_t h1 = static_cast<uint32_t>(cur_h[p1]) << 2;
            const uint32_t h2 = static_cast<uint32_t>(cur_h[p2]) << 2;
            const uint32_t h3 = static_cast<uint32_t>(cur_h[p3]) << 2;

            uint8_t bp_packed = 0u;
            __half out_c[4];
            uint16_t out_h[4];
            float local_min = 65504.0f;

            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const uint32_t ud = static_cast<uint32_t>(d);
                half2 e01 = __hsub2(decode_mul1_pair(h0 | ud, h1 | ud), wt2);
                half2 e23 = __hsub2(decode_mul1_pair(h2 | ud, h3 | ud), wt2);
                half2 t01 = __hfma2(e01, e01, c01);
                half2 t23 = __hfma2(e23, e23, c23);

                __half tot0 = __low2half(t01);
                __half tot1 = __high2half(t01);
                __half tot2 = __low2half(t23);
                __half tot3 = __high2half(t23);

                __half best = tot0;
                uint32_t best_q = 0u;
                uint32_t best_h = (h0 | ud) & 0x3FFFu;
                if (__hlt(tot1, best)) { best = tot1; best_q = 1u; best_h = (h1 | ud) & 0x3FFFu; }
                if (__hlt(tot2, best)) { best = tot2; best_q = 2u; best_h = (h2 | ud) & 0x3FFFu; }
                if (__hlt(tot3, best)) { best = tot3; best_q = 3u; best_h = (h3 | ud) & 0x3FFFu; }

                out_c[d] = best;
                out_h[d] = static_cast<uint16_t>(best_h);
                local_min = fminf(local_min, __half2float(best));
                bp_packed |= static_cast<uint8_t>(best_q << (d << 1));
            }

            const uint32_t s_base = static_cast<uint32_t>(tid) << 2;
            *reinterpret_cast<uint64_t*>(nxt_c + s_base) = *reinterpret_cast<const uint64_t*>(out_c);
            *reinterpret_cast<uint64_t*>(nxt_h + s_base) = *reinterpret_cast<const uint64_t*>(out_h);
            if (write_bp) s_bp[(step - warmup_steps) * 64 + tid] = bp_packed;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_min = fminf(local_min, __shfl_xor_sync(0xFFFFFFFFu, local_min, off));
            }
            if (lane_id == 0) s_wmin[warp_id] = local_min;
            __syncthreads();
            if (tid == 0) s_pmin = fminf(s_wmin[0], s_wmin[1]);
            __syncthreads();

            __half* tc = cur_c; cur_c = nxt_c; nxt_c = tc;
            uint16_t* th = cur_h; cur_h = nxt_h; nxt_h = th;
        }

        uint32_t best_pair = 0xFFFFFFFFu;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int s = tid + (k << 6);
            uint16_t hbits = *reinterpret_cast<const uint16_t*>(cur_c + s);
            uint32_t packed = (static_cast<uint32_t>(hbits) << 16) | static_cast<uint32_t>(s);
            if (packed < best_pair) best_pair = packed;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, best_pair, off);
            if (other < best_pair) best_pair = other;
        }
        if (lane_id == 0) s_wbest[warp_id] = best_pair;
        __syncthreads();

        if (tid == 0) {
            uint32_t v = (s_wbest[0] < s_wbest[1]) ? s_wbest[0] : s_wbest[1];
            uint32_t st = v & 0xFFu;
            for (int i = 255; i >= 0; --i) {
                s_sym[i] = static_cast<uint8_t>(st & 3u);
                const uint32_t g = st >> 2;
                const uint32_t d = st & 3u;
                const uint8_t bp_byte = s_bp[i * 64 + g];
                const uint32_t q = (bp_byte >> (d << 1)) & 3u;
                st = (q << 6) | g;
            }
        }
        __syncthreads();

        if (tid < 16) {
            uint32_t w = 0u;
            const int base = tid << 4;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                w |= (static_cast<uint32_t>(s_sym[base + j]) << (30 - (j << 1)));
            }
            reinterpret_cast<uint32_t*>(trellis_2b + tile * 32)[tid] = w;
        }
        __syncthreads();
    }
}

} // namespace surgical

extern "C" {

int surgical_viterbi_mul1_2b_quantize(
    const uint16_t* trellis_3b,
    uint16_t* trellis_2b,
    uint8_t* g_bp_pool,
    int64_t num_tiles,
    int32_t state_bits,
    int32_t warmup_steps,
    int32_t num_blocks,
    cudaStream_t stream
) {
    if (num_tiles <= 0) return 0;
    if (warmup_steps < 0 || warmup_steps > 32) return -1;

    if (state_bits == 14) {
        const int grid = (num_blocks > 0) ? num_blocks : 48;
        const size_t smem = 65536 + 512 + 96 + 128 + 128 + 256 + 16; // 66,672 B
        cudaError_t err = cudaFuncSetAttribute(
            surgical::viterbi_mul1_2b_exact16384_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)
        );
        if (err != cudaSuccess) return -2;
        surgical::viterbi_mul1_2b_exact16384_kernel<<<grid, 1024, smem, stream>>>(
            trellis_3b, trellis_2b, g_bp_pool, num_tiles, warmup_steps
        );
    } else if (state_bits == 10) {
        const int grid = (num_blocks > 0) ? num_blocks : 288;
        surgical::viterbi_mul1_2b_s1024_kernel<<<grid, 256, 0, stream>>>(
            trellis_3b, trellis_2b, g_bp_pool, num_tiles, warmup_steps
        );
    } else if (state_bits == 8) {
        const int grid = (num_blocks > 0) ? num_blocks : 192;
        surgical::viterbi_mul1_2b_s256_kernel<<<grid, 64, 0, stream>>>(
            trellis_3b, trellis_2b, num_tiles, warmup_steps
        );
    } else {
        return -3;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

} // extern "C"
