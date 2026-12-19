/*
 * Surgical V3-DSV41 — SM121a Skinny Decode & DSpark Verify Hybrid MoE Kernel (v3)
 * Copyright 2026 Jeff (@jeff-defuser) and Contributors.
 * Licensed under the Apache License, Version 2.0 (Clean-Room).
 *
 * High-bandwidth GB10 (sm_121a, 48 SMs, 273 GB/s LPDDR5x) design:
 *   - M = 1..24, dynamic top_k = 1..12 (never hardcoded to 6)
 *   - Single-launch mixed-tier dispatch: TIER_NVFP4 (0), TIER_MUL1_3B (1), TIER_MUL1_2B (2)
 *   - ZERO live activation quantization (clean BF16 / register-rotated FP16)
 *   - 4-warp (128-thread, 64-col) CTAs -> 4 x 96B = 384B = EXACTLY 3 x 128B cache lines (0 half-line waste!)
 *   - Deterministic Split-K=2 on gate_up (432 CTAs @ M=1, zero atomicAdd!) + 3-stage cp.async pipeline
 *   - Exact DeepSeek-V4.1 swiglu_limit=10.0 clamp & bitwise-deterministic top-k combine
 *   - 100% CUDA-Graph capturable (fixed grid, zero host sync, zero runtime malloc)
 */

#include "ptx_sm121_common.cuh"

namespace surgical {

static constexpr int HYBRID_MAX_EXPERTS = 512;

struct HybridWorkspace {
    int32_t* d_num_unique;       // [1]
    int32_t* unique_expert_ids;  // [320]
    int32_t* unique_slot;        // [320]
    int32_t* expert_pair_start;  // [320]
    int32_t* expert_pair_count;  // [320]
    int32_t* sorted_tok_idx;     // [320]
    int32_t* orig_to_sorted;     // [320]
    uint8_t* unique_tier;        // [320]
    half*    x_rot_w1;           // [P, K] FP16
    half*    x_rot_w3;           // [P, K] FP16
    half*    y_gate_s0;          // [P, N] FP16 (split-K half 0)
    half*    y_gate_s1;          // [P, N] FP16 (split-K half 1)
    half*    y_up_s0;            // [P, N] FP16 (split-K half 0)
    half*    y_up_s1;            // [P, N] FP16 (split-K half 1)
    uint16_t* inter_buf;         // [P, N] (FP16 rot for MUL1, BF16 for NVFP4)
    half*    y_down;             // [P, K] FP16
};

struct HybridWeights {
    int32_t num_experts;
    const uint8_t* tier_id;
    const int32_t* tier_slot;

    // Bank 0: TIER_NVFP4
    const uint8_t* nv_w13_w;
    const uint8_t* nv_w13_s;
    const float*   nv_w13_s2;
    const uint8_t* nv_w2_w;
    const uint8_t* nv_w2_s;
    const float*   nv_w2_s2;

    // Bank 1: TIER_MUL1_3B
    const uint16_t* m3_w1_t;
    const half*     m3_w1_suh;
    const half*     m3_w1_svh;
    const uint16_t* m3_w3_t;
    const half*     m3_w3_suh;
    const half*     m3_w3_svh;
    const uint16_t* m3_w2_t;
    const half*     m3_w2_suh;
    const half*     m3_w2_svh;

    // Bank 2: TIER_MUL1_2B
    const uint16_t* m2_w1_t;
    const half*     m2_w1_suh;
    const half*     m2_w1_svh;
    const uint16_t* m2_w3_t;
    const half*     m2_w3_suh;
    const half*     m2_w3_svh;
    const uint16_t* m2_w2_t;
    const half*     m2_w2_suh;
    const half*     m2_w2_svh;
};

// ============================================================================
// Kernel 0: Fast Parallel Single-CTA On-Device Routing Grouper (~4 us)
// ============================================================================

__global__ __launch_bounds__(256)
void group_routes_sm121_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ tier_id,
    const int32_t* __restrict__ tier_slot,
    int32_t M,
    int32_t top_k,
    int32_t num_experts,
    int32_t* __restrict__ d_num_unique,
    int32_t* __restrict__ unique_expert_ids,
    uint8_t* __restrict__ unique_tier,
    int32_t* __restrict__ unique_slot,
    int32_t* __restrict__ expert_pair_start,
    int32_t* __restrict__ expert_pair_count,
    int32_t* __restrict__ sorted_tok_idx,
    int32_t* __restrict__ orig_to_sorted
) {
    __shared__ int32_t s_counts[HYBRID_MAX_EXPERTS];
    __shared__ int32_t s_cursor[HYBRID_MAX_EXPERTS];
    __shared__ int32_t s_warp_nz[16];
    __shared__ int32_t s_warp_sum[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int P = M * top_k;

    for (int e = tid; e < HYBRID_MAX_EXPERTS; e += 256) {
        s_counts[e] = 0;
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        int eid = topk_ids[p];
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&s_counts[eid], 1);
        }
    }
    __syncthreads();

    // Parallel 2-pass prefix sum across 512 experts (16 warps of 32 experts -> 2 passes of 8 warps)
    int e0 = tid;
    int e1 = tid + 256;
    int c0 = (e0 < num_experts) ? s_counts[e0] : 0;
    int c1 = (e1 < num_experts) ? s_counts[e1] : 0;
    int nz0 = (c0 > 0) ? 1 : 0;
    int nz1 = (c1 > 0) ? 1 : 0;

    // Warp inclusive scans
    int p_c0 = c0, p_nz0 = nz0;
    int p_c1 = c1, p_nz1 = nz1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc0 = __shfl_up_sync(0xFFFFFFFFu, p_c0, off);
        int vn0 = __shfl_up_sync(0xFFFFFFFFu, p_nz0, off);
        int vc1 = __shfl_up_sync(0xFFFFFFFFu, p_c1, off);
        int vn1 = __shfl_up_sync(0xFFFFFFFFu, p_nz1, off);
        if (lane_id >= off) { p_c0 += vc0; p_nz0 += vn0; p_c1 += vc1; p_nz1 += vn1; }
    }
    if (lane_id == 31) {
        s_warp_sum[warp_id]     = p_c0;
        s_warp_nz[warp_id]      = p_nz0;
        s_warp_sum[warp_id + 8] = p_c1;
        s_warp_nz[warp_id + 8]  = p_nz1;
    }
    __syncthreads();

    if (warp_id == 0 && lane_id < 16) {
        int ws = s_warp_sum[lane_id];
        int wn = s_warp_nz[lane_id];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int vs = __shfl_up_sync(0x0000FFFFu, ws, off, 16);
            int vn = __shfl_up_sync(0x0000FFFFu, wn, off, 16);
            if (lane_id >= off) { ws += vs; wn += vn; }
        }
        s_warp_sum[lane_id] = ws;
        s_warp_nz[lane_id]  = wn;
        if (lane_id == 15) *d_num_unique = wn;
    }
    __syncthreads();

    int base_c0 = (warp_id > 0) ? s_warp_sum[warp_id - 1] : 0;
    int base_n0 = (warp_id > 0) ? s_warp_nz[warp_id - 1]  : 0;
    int base_c1 = s_warp_sum[warp_id + 7];
    int base_n1 = s_warp_nz[warp_id + 7];

    int off0 = base_c0 + p_c0 - c0;
    int u0   = base_n0 + p_nz0 - nz0;
    int off1 = base_c1 + p_c1 - c1;
    int u1   = base_n1 + p_nz1 - nz1;

    if (e0 < num_experts) {
        s_cursor[e0] = off0;
        if (c0 > 0) {
            unique_expert_ids[u0] = e0;
            unique_tier[u0]       = tier_id[e0];
            unique_slot[u0]       = tier_slot[e0];
            expert_pair_start[u0] = off0;
            expert_pair_count[u0] = c0;
        }
    }
    if (e1 < num_experts) {
        s_cursor[e1] = off1;
        if (c1 > 0) {
            unique_expert_ids[u1] = e1;
            unique_tier[u1]       = tier_id[e1];
            unique_slot[u1]       = tier_slot[e1];
            expert_pair_start[u1] = off1;
            expert_pair_count[u1] = c1;
        }
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        int eid = topk_ids[p];
        if (eid >= 0 && eid < num_experts) {
            int pos = atomicAdd(&s_cursor[eid], 1);
            sorted_tok_idx[pos] = p / top_k;
            orig_to_sorted[p]   = pos;
        } else {
            orig_to_sorted[p] = -1;
        }
    }
}

// ============================================================================
// Kernel 1: Pre-Rotate x * suh @ H_128 ONCE per Active Expert (~4 us)
// ============================================================================

__global__ __launch_bounds__(128)
void hybrid_prep_x_rot_sm121_kernel(
    const __nv_bfloat16* __restrict__ x,
    int32_t K,
    HybridWeights W,
    HybridWorkspace WS
) {
    const int u = blockIdx.z;
    if (u >= *WS.d_num_unique) return;
    const uint8_t tier = WS.unique_tier[u];
    if (tier == TIER_NVFP4) return;

    const int kb = blockIdx.x;
    const int proj = blockIdx.y;
    const int32_t slot = WS.unique_slot[u];
    const int32_t p_start = WS.expert_pair_start[u];
    const int32_t count = WS.expert_pair_count[u];

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int k_off = (kb << 7) + (lane_id << 2);

    const half* suh = (tier == TIER_MUL1_3B)
        ? ((proj == 0 ? W.m3_w1_suh : W.m3_w3_suh) + (int64_t)slot * K + k_off)
        : ((proj == 0 ? W.m2_w1_suh : W.m2_w3_suh) + (int64_t)slot * K + k_off);
    const float s0 = __half2float(suh[0]);
    const float s1 = __half2float(suh[1]);
    const float s2 = __half2float(suh[2]);
    const float s3 = __half2float(suh[3]);

    half* dst_base = (proj == 0) ? WS.x_rot_w1 : WS.x_rot_w3;

    for (int c = warp_id; c < count; c += 4) {
        const int pos = p_start + c;
        const int tok = WS.sorted_tok_idx[pos];
        const __nv_bfloat16* xp = x + (int64_t)tok * K + k_off;
        float v0 = __bfloat162float(xp[0]) * s0;
        float v1 = __bfloat162float(xp[1]) * s1;
        float v2 = __bfloat162float(xp[2]) * s2;
        float v3 = __bfloat162float(xp[3]) * s3;
        warp_hadamard_128_norm(v0, v1, v2, v3, lane_id);
        half* dst = dst_base + (int64_t)pos * K + k_off;
        half2 h01 = __floats2half2_rn(v0, v1);
        half2 h23 = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(dst) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23)
        );
    }
}

// ============================================================================
// Device Helper: 3-Stage cp.async Pipelined Warp MUL1 GEMV/GEMM (0 __syncthreads!)
// ============================================================================

template <int K_BITS>
__device__ __forceinline__ void mul1_warp_pipelined_16col(
    const half* __restrict__ x_rot,
    int32_t p_start,
    int32_t count,
    int32_t K_in,
    int32_t N_out,
    int32_t nt,
    int32_t kt_begin,
    int32_t kt_end,
    const uint16_t* __restrict__ trellis_e,
    half* __restrict__ y_out,
    uint32_t (*s_warp_tile)[24]              // [3][24] 3-stage ring buffer owned exclusively by warp
) {
    constexpr int VEC16 = K_BITS * 2;
    constexpr int TILE_U16 = K_BITS * 16;
    const int lane_id = threadIdx.x & 31;
    const int N_tiles = N_out >> 4;
    const int col_base = nt << 4;
    const int num_kt = kt_end - kt_begin;
    if (num_kt <= 0) return;

    auto issue_tile = [&](int stage, int kt_abs) {
        if (lane_id < VEC16) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                trellis_e + ((int64_t)kt_abs * N_tiles + nt) * TILE_U16
            );
            cp_async_cg_16(&s_warp_tile[stage][lane_id << 2], src + (lane_id << 2));
        }
        cp_async_commit();
    };

    if (count == 1) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const int r0 = (lane_id & 3) << 1;
        const int r2 = r0 + 8;
        const half* xp = x_rot + (int64_t)p_start * K_in;

        // Prime 2 tiles in flight (3-stage ring buffer -> 2 prefetches overlap compute!)
        issue_tile(0, kt_begin);
        if (num_kt > 1) issue_tile(1, kt_begin + 1);

        int cur_s = 0;
        int pre_s = 2;
        for (int i = 0; i < num_kt; ++i) {
            const int pre_i = i + 2;
            if (pre_i < num_kt) {
                issue_tile(pre_s, kt_begin + pre_i);
                cp_async_wait_group<2>();
            } else if (i + 1 < num_kt) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncwarp();

            half2 f0_01, f0_23, f1_01, f1_23;
            unpack_mul1_tile_8<K_BITS>(s_warp_tile[cur_s], lane_id, f0_01, f0_23, f1_01, f1_23);

            const int base_k = (kt_begin + i) << 4;
            const uint32_t xu01 = __ldg(reinterpret_cast<const uint32_t*>(xp + base_k + r0));
            const uint32_t xu23 = __ldg(reinterpret_cast<const uint32_t*>(xp + base_k + r2));
            const half2 x01 = *reinterpret_cast<const half2*>(&xu01);
            const half2 x23 = *reinterpret_cast<const half2*>(&xu23);

            const float xf0 = __half2float(__low2half(x01));
            const float xf1 = __half2float(__high2half(x01));
            const float xf2 = __half2float(__low2half(x23));
            const float xf3 = __half2float(__high2half(x23));

            acc0 = fmaf(xf0, __half2float(__low2half(f0_01)), acc0);
            acc0 = fmaf(xf1, __half2float(__high2half(f0_01)), acc0);
            acc0 = fmaf(xf2, __half2float(__low2half(f0_23)), acc0);
            acc0 = fmaf(xf3, __half2float(__high2half(f0_23)), acc0);

            acc1 = fmaf(xf0, __half2float(__low2half(f1_01)), acc1);
            acc1 = fmaf(xf1, __half2float(__high2half(f1_01)), acc1);
            acc1 = fmaf(xf2, __half2float(__low2half(f1_23)), acc1);
            acc1 = fmaf(xf3, __half2float(__high2half(f1_23)), acc1);

            cur_s = (cur_s == 2) ? 0 : (cur_s + 1);
            pre_s = (pre_s == 2) ? 0 : (pre_s + 1);
            __syncwarp();
        }

        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

        if ((lane_id & 3) == 0) {
            const int c0 = col_base + (lane_id >> 2);
            half* yp = y_out + (int64_t)p_start * N_out;
            yp[c0]     = __float2half(acc0);
            yp[c0 + 8] = __float2half(acc1);
        }
        return;
    }

    const int mma_r0 = lane_id >> 2;
    const int mma_r1 = mma_r0 + 8;
    const int mma_kp = (lane_id & 3) << 1;

    for (int mb = 0; mb < count; mb += 16) {
        const int m_cur = min(16, count - mb);
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

        issue_tile(0, kt_begin);
        if (num_kt > 1) issue_tile(1, kt_begin + 1);

        int cur_s = 0;
        int pre_s = 2;
        for (int i = 0; i < num_kt; ++i) {
            const int pre_i = i + 2;
            if (pre_i < num_kt) {
                issue_tile(pre_s, kt_begin + pre_i);
                cp_async_wait_group<2>();
            } else if (i + 1 < num_kt) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncwarp();

            half2 f0_01, f0_23, f1_01, f1_23;
            unpack_mul1_tile_8<K_BITS>(s_warp_tile[cur_s], lane_id, f0_01, f0_23, f1_01, f1_23);

            const int base_k = (kt_begin + i) << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (mma_r0 < m_cur) {
                const half* xp0 = x_rot + (int64_t)(p_start + mb + mma_r0) * K_in + base_k + mma_kp;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 8));
            }
            if (mma_r1 < m_cur) {
                const half* xp1 = x_rot + (int64_t)(p_start + mb + mma_r1) * K_in + base_k + mma_kp;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 8));
            }

            mma_m16n8k16_f32_f16(
                d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3,
                *reinterpret_cast<const uint32_t*>(&f0_01),
                *reinterpret_cast<const uint32_t*>(&f0_23)
            );
            mma_m16n8k16_f32_f16(
                d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3,
                *reinterpret_cast<const uint32_t*>(&f1_01),
                *reinterpret_cast<const uint32_t*>(&f1_23)
            );
            cur_s = (cur_s == 2) ? 0 : (cur_s + 1);
            pre_s = (pre_s == 2) ? 0 : (pre_s + 1);
            __syncwarp();
        }

        const int col0 = col_base + mma_kp;
        if (mma_r0 < m_cur) {
            half* yp0 = y_out + (int64_t)(p_start + mb + mma_r0) * N_out + col0;
            yp0[0] = __float2half(d0_0);
            yp0[1] = __float2half(d0_1);
            yp0[8] = __float2half(d1_0);
            yp0[9] = __float2half(d1_1);
        }
        if (mma_r1 < m_cur) {
            half* yp1 = y_out + (int64_t)(p_start + mb + mma_r1) * N_out + col0;
            yp1[0] = __float2half(d0_2);
            yp1[1] = __float2half(d0_3);
            yp1[8] = __float2half(d1_2);
            yp1[9] = __float2half(d1_3);
        }
    }
}

// ============================================================================
// Device Helper: Coalesced NVFP4 W4A16 (64 cols, 128 threads = 8x16 lanes, split-K)
// ============================================================================

template <bool USE_SORTED_TOK>
__device__ __forceinline__ void nvfp4_cta_64col(
    const __nv_bfloat16* __restrict__ x_src,
    const int32_t* __restrict__ sorted_tok_idx,
    int32_t p_start,
    int32_t count,
    int32_t K_in,
    int32_t k_begin,
    int32_t k_end,
    int32_t N_out,
    int32_t n_base,
    int32_t nv_row_offset,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    float scale_2,
    half* __restrict__ y_out
) {
    const int tid = threadIdx.x;
    const int sub_warp = tid >> 4; // 0..7 (8 rows concurrently)
    const int lane16 = tid & 15;   // 0..15 (128B coalesced uint2 loads)
    const int half_K = K_in >> 1;
    const int scale_K = K_in >> 4;

    for (int mb = 0; mb < count; mb += 4) {
        const int m_sub = min(4, count - mb);
        int32_t ridx[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            ridx[c] = (c < m_sub) ? (USE_SORTED_TOK ? sorted_tok_idx[p_start + mb + c] : (p_start + mb + c)) : 0;
        }

        #pragma unroll 1
        for (int r_iter = 0; r_iter < 8; ++r_iter) {
            const int local_row = sub_warp + (r_iter << 3);
            const int g_row = nv_row_offset + n_base + local_row;
            const uint8_t* wr = w_e + (int64_t)g_row * half_K;
            const uint8_t* sr = s_e + (int64_t)g_row * scale_K;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int k0 = k_begin; k0 < k_end; k0 += 256) {
                const int k_lane = k0 + (lane16 << 4);
                if (k_lane < k_end) {
                    const uint2 packed = __ldg(reinterpret_cast<const uint2*>(wr + (k_lane >> 1)));
                    const float sc = decode_fp8_e4m3(__ldg(sr + (k_lane >> 4)));
                    const uint32_t words[2] = {packed.x, packed.y};

                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < m_sub) {
                            const __nv_bfloat16* xp = x_src + (int64_t)ridx[c] * K_in + k_lane;
                            float p = 0.0f;
                            #pragma unroll
                            for (int wi = 0; wi < 2; ++wi) {
                                const uint32_t wv = words[wi];
                                #pragma unroll
                                for (int bi = 0; bi < 4; ++bi) {
                                    const half2 h = decode_e2m1x2_to_h2(static_cast<uint8_t>((wv >> (bi * 8)) & 0xFFu));
                                    const int ko = (wi << 3) + (bi << 1);
                                    p = fmaf(__bfloat162float(__ldg(xp + ko)),     __half2float(__low2half(h)),  p);
                                    p = fmaf(__bfloat162float(__ldg(xp + ko + 1)), __half2float(__high2half(h)), p);
                                }
                            }
                            acc[c] = fmaf(p, sc, acc[c]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < m_sub) {
                    float v = acc[c];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 16);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 16);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 16);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8, 16);
                    if (lane16 == 0) {
                        y_out[(int64_t)(p_start + mb + c) * N_out + n_base + local_row] =
                            __float2half(v * scale_2);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2: 384B-Aligned (4-Warp) Split-K=2 Unified Mixed-Tier Gate+Up GEMM
// ============================================================================
// Grid: dim3(N >> 6, max_unique, 4)  (blockIdx.z: 0=w1_s0, 1=w1_s1, 2=w3_s0, 3=w3_s1)
// Block: 128 (4 warps -> 4 x 96B = 384B = EXACTLY 3 x 128B cache lines!)

__global__ __launch_bounds__(128, 4)
void moe_hybrid_gate_up_sm121_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t K,
    int32_t N,
    HybridWeights W,
    HybridWorkspace WS
) {
    const int u = blockIdx.z;
    if (u >= *WS.d_num_unique) return;

    const int n_block = blockIdx.x;
    const int proj = blockIdx.y >> 1; // 0 = w1, 1 = w3
    const int sk   = blockIdx.y & 1;  // 0 = first half of K, 1 = second half of K
    const uint8_t tier = WS.unique_tier[u];
    const int32_t slot = WS.unique_slot[u];
    const int32_t p_start = WS.expert_pair_start[u];
    const int32_t count = WS.expert_pair_count[u];

    __shared__ alignas(16) uint32_t s_tile[4][3][24];
    const int warp_id = threadIdx.x >> 5;
    const int nt = (n_block << 2) + warp_id;

    half* y_dst = (proj == 0)
        ? (sk == 0 ? WS.y_gate_s0 : WS.y_gate_s1)
        : (sk == 0 ? WS.y_up_s0   : WS.y_up_s1);

    const int K_tiles = K >> 4;
    const int N_tiles = N >> 4;
    const int kt_mid  = (K_tiles >> 1);
    const int kt_beg  = (sk == 0) ? 0 : kt_mid;
    const int kt_end  = (sk == 0) ? kt_mid : K_tiles;

    if (tier == TIER_MUL1_3B) {
        const uint16_t* t_base = (proj == 0 ? W.m3_w1_t : W.m3_w3_t) + (int64_t)slot * K_tiles * N_tiles * 48;
        const half* x_rot = (proj == 0) ? WS.x_rot_w1 : WS.x_rot_w3;
        mul1_warp_pipelined_16col<3>(x_rot, p_start, count, K, N, nt, kt_beg, kt_end, t_base, y_dst, s_tile[warp_id]);
    } else if (tier == TIER_MUL1_2B) {
        const uint16_t* t_base = (proj == 0 ? W.m2_w1_t : W.m2_w3_t) + (int64_t)slot * K_tiles * N_tiles * 32;
        const half* x_rot = (proj == 0) ? WS.x_rot_w1 : WS.x_rot_w3;
        mul1_warp_pipelined_16col<2>(x_rot, p_start, count, K, N, nt, kt_beg, kt_end, t_base, y_dst, s_tile[warp_id]);
    } else {
        const int64_t w_stride = (int64_t)(2 * N) * (K >> 1);
        const int64_t s_stride = (int64_t)(2 * N) * (K >> 4);
        nvfp4_cta_64col<true>(
            x_bf16, WS.sorted_tok_idx, p_start, count, K, kt_beg << 4, kt_end << 4, N, n_block << 6,
            (proj == 0 ? 0 : N),
            W.nv_w13_w + (int64_t)slot * w_stride,
            W.nv_w13_s + (int64_t)slot * s_stride,
            W.nv_w13_s2[(int64_t)slot * 2 + proj],
            y_dst
        );
    }
}

// ============================================================================
// Kernel 3: Fused Split-K Sum + (H_128*svh) + Clamped SwiGLU + (MUL1 w2.suh*H_128)
// ============================================================================

__global__ __launch_bounds__(128)
void hybrid_post_swiglu_sm121_kernel(
    int32_t N,
    float swiglu_limit,
    HybridWeights W,
    HybridWorkspace WS
) {
    const int u = blockIdx.y;
    if (u >= *WS.d_num_unique) return;

    const int nb = blockIdx.x;
    const uint8_t tier = WS.unique_tier[u];
    const int32_t slot = WS.unique_slot[u];
    const int32_t p_start = WS.expert_pair_start[u];
    const int32_t count = WS.expert_pair_count[u];

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_off = (nb << 7) + (lane_id << 2);

    for (int c = warp_id; c < count; c += 4) {
        const int pos = p_start + c;
        const half* g0p = WS.y_gate_s0 + (int64_t)pos * N + n_off;
        const half* g1p = WS.y_gate_s1 + (int64_t)pos * N + n_off;
        const half* u0p = WS.y_up_s0   + (int64_t)pos * N + n_off;
        const half* u1p = WS.y_up_s1   + (int64_t)pos * N + n_off;

        float g0 = __half2float(g0p[0]) + __half2float(g1p[0]);
        float g1 = __half2float(g0p[1]) + __half2float(g1p[1]);
        float g2 = __half2float(g0p[2]) + __half2float(g1p[2]);
        float g3 = __half2float(g0p[3]) + __half2float(g1p[3]);

        float u0 = __half2float(u0p[0]) + __half2float(u1p[0]);
        float u1 = __half2float(u0p[1]) + __half2float(u1p[1]);
        float u2 = __half2float(u0p[2]) + __half2float(u1p[2]);
        float u3 = __half2float(u0p[3]) + __half2float(u1p[3]);

        if (tier == TIER_MUL1_3B || tier == TIER_MUL1_2B) {
            const half* sv1 = (tier == TIER_MUL1_3B ? W.m3_w1_svh : W.m2_w1_svh) + (int64_t)slot * N + n_off;
            const half* sv3 = (tier == TIER_MUL1_3B ? W.m3_w3_svh : W.m2_w3_svh) + (int64_t)slot * N + n_off;
            const half* su2 = (tier == TIER_MUL1_3B ? W.m3_w2_suh : W.m2_w2_suh) + (int64_t)slot * N + n_off;
            warp_hadamard_128_norm(g0, g1, g2, g3, lane_id);
            warp_hadamard_128_norm(u0, u1, u2, u3, lane_id);
            float v0 = clamped_swiglu_f32(g0 * __half2float(sv1[0]), u0 * __half2float(sv3[0]), swiglu_limit) * __half2float(su2[0]);
            float v1 = clamped_swiglu_f32(g1 * __half2float(sv1[1]), u1 * __half2float(sv3[1]), swiglu_limit) * __half2float(su2[1]);
            float v2 = clamped_swiglu_f32(g2 * __half2float(sv1[2]), u2 * __half2float(sv3[2]), swiglu_limit) * __half2float(su2[2]);
            float v3 = clamped_swiglu_f32(g3 * __half2float(sv1[3]), u3 * __half2float(sv3[3]), swiglu_limit) * __half2float(su2[3]);
            warp_hadamard_128_norm(v0, v1, v2, v3, lane_id);
            half* dst = reinterpret_cast<half*>(WS.inter_buf) + (int64_t)pos * N + n_off;
            dst[0] = __float2half(v0); dst[1] = __float2half(v1);
            dst[2] = __float2half(v2); dst[3] = __float2half(v3);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(WS.inter_buf) + (int64_t)pos * N + n_off;
            dst[0] = __float2bfloat16(clamped_swiglu_f32(g0, u0, swiglu_limit));
            dst[1] = __float2bfloat16(clamped_swiglu_f32(g1, u1, swiglu_limit));
            dst[2] = __float2bfloat16(clamped_swiglu_f32(g2, u2, swiglu_limit));
            dst[3] = __float2bfloat16(clamped_swiglu_f32(g3, u3, swiglu_limit));
        }
    }
}

// ============================================================================
// Kernel 4: 384B-Aligned (4-Warp) Unified Mixed-Tier Down Projection (w2: N -> K)
// ============================================================================

__global__ __launch_bounds__(128, 4)
void moe_hybrid_down_sm121_kernel(
    int32_t K,
    int32_t N,
    HybridWeights W,
    HybridWorkspace WS
) {
    const int u = blockIdx.y;
    if (u >= *WS.d_num_unique) return;

    const int n_block = blockIdx.x;
    const uint8_t tier = WS.unique_tier[u];
    const int32_t slot = WS.unique_slot[u];
    const int32_t p_start = WS.expert_pair_start[u];
    const int32_t count = WS.expert_pair_count[u];

    __shared__ alignas(16) uint32_t s_tile[4][3][24];
    const int warp_id = threadIdx.x >> 5;
    const int nt = (n_block << 2) + warp_id;

    const int N_tiles = N >> 4;
    const int K_tiles = K >> 4;

    if (tier == TIER_MUL1_3B) {
        const uint16_t* t_base = W.m3_w2_t + (int64_t)slot * N_tiles * K_tiles * 48;
        mul1_warp_pipelined_16col<3>(
            reinterpret_cast<const half*>(WS.inter_buf), p_start, count, N, K, nt, 0, N_tiles, t_base, WS.y_down, s_tile[warp_id]
        );
    } else if (tier == TIER_MUL1_2B) {
        const uint16_t* t_base = W.m2_w2_t + (int64_t)slot * N_tiles * K_tiles * 32;
        mul1_warp_pipelined_16col<2>(
            reinterpret_cast<const half*>(WS.inter_buf), p_start, count, N, K, nt, 0, N_tiles, t_base, WS.y_down, s_tile[warp_id]
        );
    } else {
        const int64_t w_stride = (int64_t)K * (N >> 1);
        const int64_t s_stride = (int64_t)K * (N >> 4);
        nvfp4_cta_64col<false>(
            reinterpret_cast<const __nv_bfloat16*>(WS.inter_buf),
            nullptr, p_start, count, N, 0, N, K, n_block << 6, 0,
            W.nv_w2_w + (int64_t)slot * w_stride,
            W.nv_w2_s + (int64_t)slot * s_stride,
            W.nv_w2_s2[slot],
            WS.y_down
        );
    }
}

// ============================================================================
// Kernel 5: Post-Down H_128*w2.svh + Deterministic Dynamic top_k Reduction
// ============================================================================

__global__ __launch_bounds__(128)
void hybrid_post_down_had_sm121_kernel(
    int32_t K,
    HybridWeights W,
    HybridWorkspace WS
) {
    const int u = blockIdx.y;
    if (u >= *WS.d_num_unique) return;
    const uint8_t tier = WS.unique_tier[u];
    if (tier == TIER_NVFP4) return;

    const int kb = blockIdx.x;
    const int32_t slot = WS.unique_slot[u];
    const int32_t p_start = WS.expert_pair_start[u];
    const int32_t count = WS.expert_pair_count[u];

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int k_off = (kb << 7) + (lane_id << 2);
    const half* sv = (tier == TIER_MUL1_3B ? W.m3_w2_svh : W.m2_w2_svh) + (int64_t)slot * K + k_off;
    const float s0 = __half2float(sv[0]);
    const float s1 = __half2float(sv[1]);
    const float s2 = __half2float(sv[2]);
    const float s3 = __half2float(sv[3]);

    for (int c = warp_id; c < count; c += 4) {
        const int pos = p_start + c;
        half* yp = WS.y_down + (int64_t)pos * K + k_off;
        float v0 = __half2float(yp[0]), v1 = __half2float(yp[1]);
        float v2 = __half2float(yp[2]), v3 = __half2float(yp[3]);
        warp_hadamard_128_norm(v0, v1, v2, v3, lane_id);
        yp[0] = __float2half(v0 * s0);
        yp[1] = __float2half(v1 * s1);
        yp[2] = __float2half(v2 * s2);
        yp[3] = __float2half(v3 * s3);
    }
}

__global__ __launch_bounds__(256)
void moe_hybrid_reduce_topk_sm121_kernel(
    const half*    __restrict__ y_down,
    const int32_t* __restrict__ orig_to_sorted,
    const float*   __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t M,
    int32_t top_k,
    int32_t K,
    float routed_scaling_factor
) {
    const int m = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || col >= K) return;

    float sum = 0.0f;
    const int base_p = m * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int pos = orig_to_sorted[base_p + k];
        if (pos >= 0) {
            const float w = topk_weights[base_p + k] * routed_scaling_factor;
            sum = fmaf(w, __half2float(y_down[(int64_t)pos * K + col]), sum);
        }
    }
    out[(int64_t)m * K + col] = __float2bfloat16(sum);
}

} // namespace surgical

// ============================================================================
// C-ABI Entry Point
// ============================================================================

extern "C" {

int surgical_moe_hybrid_forward_sm121(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    void* out_bf16,
    int32_t M,
    int32_t K,
    int32_t N,
    int32_t top_k,
    int32_t num_experts,
    float swiglu_limit,
    float routed_scaling_factor,
    const uint8_t* tier_id,
    const int32_t* tier_slot,
    const uint8_t* nv_w13_w,
    const uint8_t* nv_w13_s,
    const float*   nv_w13_s2,
    const uint8_t* nv_w2_w,
    const uint8_t* nv_w2_s,
    const float*   nv_w2_s2,
    const uint16_t* m3_w1_t,
    const void*     m3_w1_suh,
    const void*     m3_w1_svh,
    const uint16_t* m3_w3_t,
    const void*     m3_w3_suh,
    const void*     m3_w3_svh,
    const uint16_t* m3_w2_t,
    const void*     m3_w2_suh,
    const void*     m3_w2_svh,
    const uint16_t* m2_w1_t,
    const void*     m2_w1_suh,
    const void*     m2_w1_svh,
    const uint16_t* m2_w3_t,
    const void*     m2_w3_suh,
    const void*     m2_w3_svh,
    const uint16_t* m2_w2_t,
    const void*     m2_w2_suh,
    const void*     m2_w2_svh,
    // Preallocated scratch buffers (zero runtime malloc -> CUDA-Graph safe!):
    //   ws_meta_i32   : >= 2560 int32s
    //   ws_inter_u16  : >= 5 * max_p * N uint16s (y_gate_s0/1, y_up_s0/1, inter_buf)
    //   ws_expert_u16 : >= 3 * max_p * K uint16s (x_rot_w1, x_rot_w3, y_down)
    void* ws_meta_i32,
    void* ws_inter_u16,
    void* ws_expert_u16,
    cudaStream_t stream
) {
    if (M <= 0 || M > 24 || top_k <= 0 || top_k > 12 || num_experts <= 0 || num_experts > surgical::HYBRID_MAX_EXPERTS) {
        return -1;
    }
    if ((K & 127) != 0 || (N & 127) != 0) {
        return -2;
    }

    const int P = M * top_k;
    int32_t* meta = reinterpret_cast<int32_t*>(ws_meta_i32);
    uint16_t* inter_base = reinterpret_cast<uint16_t*>(ws_inter_u16);
    uint16_t* exp_base   = reinterpret_cast<uint16_t*>(ws_expert_u16);

    surgical::HybridWorkspace ws;
    ws.d_num_unique      = meta;
    ws.unique_expert_ids = meta + 16;
    ws.unique_slot       = meta + 16 + 320;
    ws.expert_pair_start = meta + 16 + 640;
    ws.expert_pair_count = meta + 16 + 960;
    ws.sorted_tok_idx    = meta + 16 + 1280;
    ws.orig_to_sorted    = meta + 16 + 1600;
    ws.unique_tier       = reinterpret_cast<uint8_t*>(meta + 16 + 1920);
    ws.y_gate_s0         = reinterpret_cast<half*>(inter_base);
    ws.y_gate_s1         = reinterpret_cast<half*>(inter_base + (int64_t)1 * P * N);
    ws.y_up_s0           = reinterpret_cast<half*>(inter_base + (int64_t)2 * P * N);
    ws.y_up_s1           = reinterpret_cast<half*>(inter_base + (int64_t)3 * P * N);
    ws.inter_buf         = inter_base + (int64_t)4 * P * N;
    ws.x_rot_w1          = reinterpret_cast<half*>(exp_base);
    ws.x_rot_w3          = reinterpret_cast<half*>(exp_base + (int64_t)P * K);
    ws.y_down            = reinterpret_cast<half*>(exp_base + (int64_t)2 * P * K);

    surgical::HybridWeights w;
    w.num_experts = num_experts;
    w.tier_id     = tier_id;
    w.tier_slot   = tier_slot;
    w.nv_w13_w    = nv_w13_w;
    w.nv_w13_s    = nv_w13_s;
    w.nv_w13_s2   = nv_w13_s2;
    w.nv_w2_w     = nv_w2_w;
    w.nv_w2_s     = nv_w2_s;
    w.nv_w2_s2    = nv_w2_s2;
    w.m3_w1_t     = m3_w1_t;
    w.m3_w1_suh   = reinterpret_cast<const half*>(m3_w1_suh);
    w.m3_w1_svh   = reinterpret_cast<const half*>(m3_w1_svh);
    w.m3_w3_t     = m3_w3_t;
    w.m3_w3_suh   = reinterpret_cast<const half*>(m3_w3_suh);
    w.m3_w3_svh   = reinterpret_cast<const half*>(m3_w3_svh);
    w.m3_w2_t     = m3_w2_t;
    w.m3_w2_suh   = reinterpret_cast<const half*>(m3_w2_suh);
    w.m3_w2_svh   = reinterpret_cast<const half*>(m3_w2_svh);
    w.m2_w1_t     = m2_w1_t;
    w.m2_w1_suh   = reinterpret_cast<const half*>(m2_w1_suh);
    w.m2_w1_svh   = reinterpret_cast<const half*>(m2_w1_svh);
    w.m2_w3_t     = m2_w3_t;
    w.m2_w3_suh   = reinterpret_cast<const half*>(m2_w3_suh);
    w.m2_w3_svh   = reinterpret_cast<const half*>(m2_w3_svh);
    w.m2_w2_t     = m2_w2_t;
    w.m2_w2_suh   = reinterpret_cast<const half*>(m2_w2_suh);
    w.m2_w2_svh   = reinterpret_cast<const half*>(m2_w2_svh);

    const int max_unique = (P < num_experts) ? P : num_experts;

    surgical::group_routes_sm121_kernel<<<1, 256, 0, stream>>>(
        topk_ids, tier_id, tier_slot, M, top_k, num_experts,
        ws.d_num_unique, ws.unique_expert_ids, ws.unique_tier, ws.unique_slot,
        ws.expert_pair_start, ws.expert_pair_count, ws.sorted_tok_idx, ws.orig_to_sorted
    );

    surgical::hybrid_prep_x_rot_sm121_kernel<<<dim3(K >> 7, 2, max_unique), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), K, w, ws
    );

    surgical::moe_hybrid_gate_up_sm121_kernel<<<dim3(N >> 6, 4, max_unique), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), K, N, w, ws
    );

    surgical::hybrid_post_swiglu_sm121_kernel<<<dim3(N >> 7, max_unique), 128, 0, stream>>>(
        N, swiglu_limit, w, ws
    );

    surgical::moe_hybrid_down_sm121_kernel<<<dim3(K >> 6, max_unique), 128, 0, stream>>>(
        K, N, w, ws
    );

    surgical::hybrid_post_down_had_sm121_kernel<<<dim3(K >> 7, max_unique), 128, 0, stream>>>(
        K, w, ws
    );

    surgical::moe_hybrid_reduce_topk_sm121_kernel<<<dim3((K + 255) >> 8, M), 256, 0, stream>>>(
        ws.y_down, ws.orig_to_sorted, topk_weights,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, top_k, K, routed_scaling_factor
    );

    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

} // extern "C"
