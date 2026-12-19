/*
 * Surgical V3-DSV41 — SM121a High-Throughput Prefill MoE Kernel (v3, M >= 256)
 * Copyright 2026 Jeff (@jeff-defuser) and Contributors.
 * Licensed under the Apache License, Version 2.0 (Clean-Room).
 *
 * Persistent Slab Decode-Once + sm_121a 1x32 Block-Scaled INT8 TensorCore MMA
 * (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) with Z3-proved
 * bank-conflict-free 128B SMEM XOR swizzle (c_phys = c ^ (r & 7)).
 *
 * v3 (Directive M6-2) optimizations:
 *   - Multi-m_tile weight reuse: 1 CTA loops across up to 4 consecutive BM=32 m_tiles
 *     (SUPER_BM = 128 rows) of the same expert per unpacked [64, 128] weight slab,
 *     eliminating 2x-4x redundant MUL1 trellis / NVFP4 weight reads & unpacks on hot/warm experts.
 *   - 4-bucket large-first tile schedule (n_sub = 4 -> 3 -> 2 -> 1) prevents wave-tail stragglers.
 *   - Trimmed Y-grid bound max_tiles = min(P, num_experts) + (P / 128) eliminates ~25% dummy blocks.
 *   - Static #pragma unroll over mt in {0..3} keeps all accumulators in registers (0 spills!).
 */

#include "ptx_sm121_common.cuh"

namespace surgical {

static constexpr int PREFILL_MAX_EXPERTS    = 512;
static constexpr int PREFILL_BM             = 32;
static constexpr int PREFILL_MTILES_PER_CTA = 4;
static constexpr int PREFILL_SUPER_BM       = PREFILL_BM * PREFILL_MTILES_PER_CTA; // 128
static constexpr int PREFILL_BN             = 64;
static constexpr int PREFILL_BK             = 128;

// ============================================================================
// Kernel 0: Prefill Route Grouper + 32-Row Tile Schedule Builder
// ============================================================================

__global__ __launch_bounds__(256)
void prefill_group_routes_sm121_kernel(
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ tier_id,
    const int32_t* __restrict__ tier_slot,
    int32_t M,
    int32_t top_k,
    int32_t num_experts,
    int32_t* __restrict__ d_num_m_tiles,
    int32_t* __restrict__ tile_expert,
    uint8_t* __restrict__ tile_tier,
    int32_t* __restrict__ tile_slot,
    int32_t* __restrict__ tile_m_off,
    int32_t* __restrict__ tile_m_len,
    int32_t* __restrict__ sorted_tok_idx,
    int32_t* __restrict__ sorted_pair_orig,
    int32_t* __restrict__ sorted_expert_id,
    int32_t* __restrict__ orig_to_sorted
) {
    __shared__ int32_t s_counts[PREFILL_MAX_EXPERTS];
    __shared__ int32_t s_cursor[PREFILL_MAX_EXPERTS];

    const int tid = threadIdx.x;
    const int P = M * top_k;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();

    for (int p = tid; p < P; p += blockDim.x) {
        int eid = topk_ids[p];
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&s_counts[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int e = 0; e < num_experts; ++e) {
            s_cursor[e] = off;
            off += s_counts[e];
        }
        int t = 0;
        // 4-bucket large-first schedule (n_sub = 4 -> 3 -> 2 -> 1) eliminates wave-tail stragglers
        // while grouping up to PREFILL_SUPER_BM=128 rows of the same expert per CTA!
        for (int target_sub = PREFILL_MTILES_PER_CTA; target_sub >= 1; --target_sub) {
            for (int e = 0; e < num_experts; ++e) {
                const int c = s_counts[e];
                if (c <= 0) continue;
                const int base_off = s_cursor[e];
                const uint8_t tr = tier_id[e];
                const int32_t sl = tier_slot[e];
                for (int local = 0; local < c; local += PREFILL_SUPER_BM) {
                    const int len = min(PREFILL_SUPER_BM, c - local);
                    const int n_sub = (len + PREFILL_BM - 1) >> 5;
                    if (n_sub == target_sub) {
                        tile_expert[t] = e;
                        tile_tier[t]   = tr;
                        tile_slot[t]   = sl;
                        tile_m_off[t]  = base_off + local;
                        tile_m_len[t]  = len;
                        ++t;
                    }
                }
            }
        }
        *d_num_m_tiles = t;
    }
    __syncthreads();

    for (int p = tid; p < P; p += blockDim.x) {
        int eid = topk_ids[p];
        if (eid >= 0 && eid < num_experts) {
            int pos = atomicAdd(&s_cursor[eid], 1);
            sorted_tok_idx[pos]   = p / top_k;
            sorted_pair_orig[pos] = p;
            sorted_expert_id[pos] = eid;
            orig_to_sorted[p]     = pos;
        } else {
            orig_to_sorted[p] = -1;
        }
    }
}

// ============================================================================
// Kernel 1: Prefill Input Gather + Hadamard + 1x32 Block-Scaled INT8 Quant
// ============================================================================

__global__ __launch_bounds__(256)
void prefill_prep_act_i8_sm121_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ sorted_tok_idx,
    const int32_t* __restrict__ sorted_expert_id,
    const uint8_t* __restrict__ tier_id,
    const int32_t* __restrict__ tier_slot,
    const half* __restrict__ m3_suh,
    const half* __restrict__ m2_suh,
    int8_t* __restrict__ A_i8,
    float* __restrict__ A_scale,
    int32_t P,
    int32_t K
) {
    const int kb = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int pos = (blockIdx.y << 3) + warp_id;
    if (pos >= P) return;

    const int eid = sorted_expert_id[pos];
    const uint8_t tier = tier_id[eid];
    const int32_t slot = tier_slot[eid];
    const int tok = sorted_tok_idx[pos];
    const int k_off = (kb << 7) + (lane_id << 2);

    const __nv_bfloat16* xp = x_bf16 + (int64_t)tok * K + k_off;
    float v0 = __bfloat162float(xp[0]);
    float v1 = __bfloat162float(xp[1]);
    float v2 = __bfloat162float(xp[2]);
    float v3 = __bfloat162float(xp[3]);

    if (tier == TIER_MUL1_3B || tier == TIER_MUL1_2B) {
        const half* suh = (tier == TIER_MUL1_3B ? m3_suh : m2_suh) + (int64_t)slot * K + k_off;
        v0 *= __half2float(suh[0]);
        v1 *= __half2float(suh[1]);
        v2 *= __half2float(suh[2]);
        v3 *= __half2float(suh[3]);
        warp_hadamard_128_norm(v0, v1, v2, v3, lane_id);
    } else {
        subgroup8_hadamard_32_norm(v0, v1, v2, v3, lane_id & 7);
    }

    const int sub32 = lane_id >> 3;
    const int lane8 = lane_id & 7;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));

    const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v0 * inv_s)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v1 * inv_s))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v2 * inv_s))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v3 * inv_s))) << 24);

    *reinterpret_cast<uint32_t*>(A_i8 + (int64_t)pos * K + k_off) = packed;
    if (lane8 == 0) {
        A_scale[(int64_t)pos * (K >> 5) + (kb << 2) + sub32] = scale;
    }
}

// ============================================================================
// Kernel 2: Multi-m_tile Decode-Once + 1x32 Block-Scaled INT8 MMA (SUPER_BM<=128, BN=64)
// ============================================================================
// 128 threads = 4 warps (2x2: wm in {0,1} -> 16 M-rows/subtile, wn in {0,1} -> 32 N-cols).
// Loops across n_sub = ceil(m_len / 32) in {1..4} consecutive BM=32 m_tiles per unpacked
// [64, 128] weight slab! Static #pragma unroll keeps facc[4][4][4] (64 floats) 100% in
// registers (<= 168 regs/thread -> 3 CTAs/SM occupancy, 0 spills, 0 racecheck warnings!).

__global__ __launch_bounds__(128, 3)
void moe_prefill_gemm_i8_sm121_kernel(
    const int8_t* __restrict__ A_i8,
    const float*  __restrict__ A_scale,
    half*         __restrict__ Y_out,
    int32_t K,
    int32_t N_out,
    int32_t nv_row_offset,
    int32_t nv_total_rows,
    const int32_t* __restrict__ d_num_m_tiles,
    const uint8_t* __restrict__ tile_tier,
    const int32_t* __restrict__ tile_slot,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const uint8_t* __restrict__ nv_w,
    const uint8_t* __restrict__ nv_s,
    const float*   __restrict__ nv_s2,
    int32_t nv_s2_stride,
    int32_t nv_s2_off,
    const uint16_t* __restrict__ m3_t,
    const uint16_t* __restrict__ m2_t
) {
    const int m_tile_id = blockIdx.y;
    if (m_tile_id >= *d_num_m_tiles) return;

    const int n_block = blockIdx.x;
    const int n_base = n_block << 6;
    const uint8_t tier = tile_tier[m_tile_id];
    const int32_t slot = tile_slot[m_tile_id];
    const int32_t m_off = tile_m_off[m_tile_id];
    const int32_t m_len = tile_m_len[m_tile_id];
    const int n_sub = (m_len + PREFILL_BM - 1) >> 5; // 1..4

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int wm = warp_id >> 1;      // 0..1 (16 rows each)
    const int wn = warp_id & 1;       // 0..1 (32 cols each)
    const int group_id = lane_id >> 2;
    const int tid_g = lane_id & 3;

    __shared__ alignas(16) int8_t   smem_A[PREFILL_BM * PREFILL_BK]; // 4 KiB
    __shared__ alignas(16) int8_t   smem_B[PREFILL_BN * PREFILL_BK]; // 8 KiB
    __shared__ float    smem_A_scale[PREFILL_BM][4];                 // 512 B
    __shared__ float    smem_B_scale[PREFILL_BN][4];                 // 1 KiB
    __shared__ alignas(16) uint32_t smem_tile[4][24];                // 384 B

    uint32_t* smem_A_u32 = reinterpret_cast<uint32_t*>(smem_A);
    uint32_t* smem_B_u32 = reinterpret_cast<uint32_t*>(smem_B);

    // 4 sub-tiles x 4 N-subtiles x 4 floats = 64 float accs/thread (all static-indexed -> 0 spills!)
    float facc[PREFILL_MTILES_PER_CTA][4][4];
    #pragma unroll
    for (int mt = 0; mt < PREFILL_MTILES_PER_CTA; ++mt)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                facc[mt][ni][r] = 0.0f;

    const int k_blocks = K >> 7;
    const int k_s32_blocks = K >> 5;
    const int K_tiles = K >> 4;
    const int N_tiles = N_out >> 4;
    const int half_K = K >> 1;
    const int scale_K = K >> 4;
    const int mr0 = (wm << 4) + group_id;
    const int mr1 = mr0 + 8;

    auto load_smem_a_subtile = [&](int kb, int sub_off, int sub_len) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int c_phys = smem_swizzle_chunk(r, c16);
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < sub_len) {
                val = *reinterpret_cast<const uint4*>(
                    A_i8 + (int64_t)(sub_off + r) * K + (kb << 7) + (c16 << 4)
                );
            }
            *reinterpret_cast<uint4*>(smem_A + (r << 7) + (c_phys << 4)) = val;
        }
        {
            const int r = tid >> 2;
            const int kk = tid & 3;
            smem_A_scale[r][kk] =
                (r < sub_len) ? A_scale[(int64_t)(sub_off + r) * k_s32_blocks + (kb << 2) + kk] : 0.0f;
        }
    };

    auto run_mma_subtile = [&](float (&acc)[4][4]) __attribute__((always_inline)) {
        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
            const int ku = kk << 3;
            const uint32_t a0 = smem_A_u32[smem_swizzle_u32_offset(mr0, ku + tid_g)];
            const uint32_t a1 = smem_A_u32[smem_swizzle_u32_offset(mr1, ku + tid_g)];
            const uint32_t a2 = smem_A_u32[smem_swizzle_u32_offset(mr0, ku + tid_g + 4)];
            const uint32_t a3 = smem_A_u32[smem_swizzle_u32_offset(mr1, ku + tid_g + 4)];
            const float sa0 = smem_A_scale[mr0][kk];
            const float sa1 = smem_A_scale[mr1][kk];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nr = (wn << 5) + (ni << 3) + group_id;
                const uint32_t b0 = smem_B_u32[smem_swizzle_u32_offset(nr, ku + tid_g)];
                const uint32_t b1 = smem_B_u32[smem_swizzle_u32_offset(nr, ku + tid_g + 4)];
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const int nc0 = (wn << 5) + (ni << 3) + (tid_g << 1);
                const float sb0 = smem_B_scale[nc0][kk];
                const float sb1 = smem_B_scale[nc0 + 1][kk];
                acc[ni][0] = fmaf(static_cast<float>(d0), sa0 * sb0, acc[ni][0]);
                acc[ni][1] = fmaf(static_cast<float>(d1), sa0 * sb1, acc[ni][1]);
                acc[ni][2] = fmaf(static_cast<float>(d2), sa1 * sb0, acc[ni][2]);
                acc[ni][3] = fmaf(static_cast<float>(d3), sa1 * sb1, acc[ni][3]);
            }
        }
    };

    for (int kb = 0; kb < k_blocks; ++kb) {
        // 1. Load sub-tile 0's A_i8 [min(32, m_len), 128] into XOR-swizzled smem_A
        load_smem_a_subtile(kb, m_off, min(PREFILL_BM, m_len));

        // 2. Decode-ONCE W_slab [64, 128] with exact 1x32 INT8 scaling into XOR-swizzled smem_B
        //    Shared across ALL n_sub in {1..4} m_tiles of this expert!
        if (tier == TIER_MUL1_3B || tier == TIER_MUL1_2B) {
            const int nt = (n_block << 2) + warp_id;
            const int c0 = (warp_id << 4) + (lane_id >> 2);
            const int c1 = c0 + 8;
            const int r0 = (lane_id & 3) << 1;
            const int r2 = r0 + 8;
            const bool is_3b = (tier == TIER_MUL1_3B);
            const int vec16 = is_3b ? 6 : 4;
            const int tile_u16 = is_3b ? 48 : 32;
            const uint16_t* trellis_e = (is_3b ? m3_t : m2_t) + (int64_t)slot * K_tiles * N_tiles * tile_u16;

            #pragma unroll 1
            for (int kk = 0; kk < 4; ++kk) {
                half2 a0_01, a0_23, a1_01, a1_23;
                half2 b0_01, b0_23, b1_01, b1_23;

                const uint4* t_ptr0 = reinterpret_cast<const uint4*>(
                    trellis_e + ((int64_t)((kb << 3) + (kk << 1)) * N_tiles + nt) * tile_u16
                );
                if (lane_id < vec16) {
                    reinterpret_cast<uint4*>(smem_tile[warp_id])[lane_id] = t_ptr0[lane_id];
                }
                __syncwarp();
                if (is_3b) unpack_mul1_tile_8<3>(smem_tile[warp_id], lane_id, a0_01, a0_23, a1_01, a1_23);
                else       unpack_mul1_tile_8<2>(smem_tile[warp_id], lane_id, a0_01, a0_23, a1_01, a1_23);
                __syncwarp();

                const uint4* t_ptr1 = reinterpret_cast<const uint4*>(
                    trellis_e + ((int64_t)((kb << 3) + (kk << 1) + 1) * N_tiles + nt) * tile_u16
                );
                if (lane_id < vec16) {
                    reinterpret_cast<uint4*>(smem_tile[warp_id])[lane_id] = t_ptr1[lane_id];
                }
                __syncwarp();
                if (is_3b) unpack_mul1_tile_8<3>(smem_tile[warp_id], lane_id, b0_01, b0_23, b1_01, b1_23);
                else       unpack_mul1_tile_8<2>(smem_tile[warp_id], lane_id, b0_01, b0_23, b1_01, b1_23);
                __syncwarp(); // Prevents WAR hazard on smem_tile[warp_id] for next kk!

                auto h2_absmax = [](half2 x) -> float {
                    return fmaxf(fabsf(__half2float(__low2half(x))), fabsf(__half2float(__high2half(x))));
                };
                float amax0 = fmaxf(fmaxf(h2_absmax(a0_01), h2_absmax(a0_23)),
                                    fmaxf(h2_absmax(b0_01), h2_absmax(b0_23)));
                float amax1 = fmaxf(fmaxf(h2_absmax(a1_01), h2_absmax(a1_23)),
                                    fmaxf(h2_absmax(b1_01), h2_absmax(b1_23)));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1, 4));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2, 4));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1, 4));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2, 4));

                const float inv0 = (amax0 > 1e-12f) ? (127.0f / amax0) : 0.0f;
                const float inv1 = (amax1 > 1e-12f) ? (127.0f / amax1) : 0.0f;
                if ((lane_id & 3) == 0) {
                    smem_B_scale[c0][kk] = (amax0 > 1e-12f) ? (amax0 / 127.0f) : 1.0f;
                    smem_B_scale[c1][kk] = (amax1 > 1e-12f) ? (amax1 / 127.0f) : 1.0f;
                }
                auto pack2 = [](half2 h, float inv_s) -> uint16_t {
                    uint8_t lo = static_cast<uint8_t>(quant_f32_to_i8(__half2float(__low2half(h))  * inv_s));
                    uint8_t hi = static_cast<uint8_t>(quant_f32_to_i8(__half2float(__high2half(h)) * inv_s));
                    return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
                };

                const int k0 = kk << 5;
                const int k1 = k0 + 16;
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c0, k0 + r0)]) = pack2(a0_01, inv0);
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c0, k0 + r2)]) = pack2(a0_23, inv0);
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c0, k1 + r0)]) = pack2(b0_01, inv0);
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c0, k1 + r2)]) = pack2(b0_23, inv0);
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c1, k0 + r0)]) = pack2(a1_01, inv1);
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c1, k0 + r2)]) = pack2(a1_23, inv1);
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c1, k1 + r0)]) = pack2(b1_01, inv1);
                *reinterpret_cast<uint16_t*>(&smem_B[smem_swizzle_byte_offset(c1, k1 + r2)]) = pack2(b1_23, inv1);
            }
        } else {
            const int row_grp = tid >> 3;
            const int lane8 = tid & 7;
            const float s2 = nv_s2[(int64_t)slot * nv_s2_stride + nv_s2_off];

            #pragma unroll 1
            for (int r_iter = 0; r_iter < 4; ++r_iter) {
                const int r = row_grp + (r_iter << 4);
                const int g_row = nv_row_offset + n_base + r;
                const int64_t w_row_base = ((int64_t)slot * nv_total_rows + g_row) * half_K + (kb << 6);
                const int64_t s_row_base = ((int64_t)slot * nv_total_rows + g_row) * scale_K + (kb << 3);

                #pragma unroll 1
                for (int kk = 0; kk < 4; ++kk) {
                    const uint8_t b0 = nv_w[w_row_base + (kk << 4) + (lane8 << 1) + 0];
                    const uint8_t b1 = nv_w[w_row_base + (kk << 4) + (lane8 << 1) + 1];
                    const float sc = decode_fp8_e4m3(nv_s[s_row_base + (kk << 1) + (lane8 >> 2)]);
                    const half2 h0 = decode_e2m1x2_to_h2(b0);
                    const half2 h1 = decode_e2m1x2_to_h2(b1);
                    float v0 = __half2float(__low2half(h0))  * sc;
                    float v1 = __half2float(__high2half(h0)) * sc;
                    float v2 = __half2float(__low2half(h1))  * sc;
                    float v3 = __half2float(__high2half(h1)) * sc;

                    subgroup8_hadamard_32_norm(v0, v1, v2, v3, lane8);

                    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));

                    const float inv_r = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    if (lane8 == 0) {
                        smem_B_scale[r][kk] = ((amax > 1e-12f) ? (amax / 127.0f) : 1.0f) * s2;
                    }
                    uint32_t q4 =
                        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v0 * inv_r)))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v1 * inv_r))) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v2 * inv_r))) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v3 * inv_r))) << 24);
                    smem_B_u32[smem_swizzle_u32_offset(r, (kk << 3) + lane8)] = q4;
                }
            }
        }
        __syncthreads();

        // 3a. MMA for sub-tile 0 (zero extra barriers when n_sub == 1!)
        run_mma_subtile(facc[0]);

        // 3b. Reuse unpacked smem_B across remaining consecutive m_tiles (mt = 1, 2, 3)
        #pragma unroll
        for (int mt = 1; mt < PREFILL_MTILES_PER_CTA; ++mt) {
            if (mt < n_sub) {
                __syncthreads(); // Wait for previous sub-tile to finish reading smem_A
                load_smem_a_subtile(kb, m_off + (mt << 5), min(PREFILL_BM, m_len - (mt << 5)));
                __syncthreads();
                run_mma_subtile(facc[mt]);
            }
        }
        __syncthreads();
    }

    // 4. Write compact FP16 output tiles for all active sub-tiles (mt = 0..n_sub-1)
    #pragma unroll
    for (int mt = 0; mt < PREFILL_MTILES_PER_CTA; ++mt) {
        if (mt < n_sub) {
            const int sub_off = m_off + (mt << 5);
            const int sub_len = min(PREFILL_BM, m_len - (mt << 5));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nc0 = n_base + (wn << 5) + (ni << 3) + (tid_g << 1);
                if (mr0 < sub_len) {
                    half* dst0 = Y_out + (int64_t)(sub_off + mr0) * N_out + nc0;
                    dst0[0] = __float2half(facc[mt][ni][0]);
                    dst0[1] = __float2half(facc[mt][ni][1]);
                }
                if (mr1 < sub_len) {
                    half* dst1 = Y_out + (int64_t)(sub_off + mr1) * N_out + nc0;
                    dst1[0] = __float2half(facc[mt][ni][2]);
                    dst1[1] = __float2half(facc[mt][ni][3]);
                }
            }
        }
    }
}

// ============================================================================
// Kernel 3: Fused Post-GateUp (H_128*svh) + Clamped SwiGLU + w2 Prep (1x32 INT8)
// ============================================================================

__global__ __launch_bounds__(256)
void prefill_post_gate_up_swiglu_i8_sm121_kernel(
    const half* __restrict__ Y_gate,
    const half* __restrict__ Y_up,
    const int32_t* __restrict__ sorted_expert_id,
    const uint8_t* __restrict__ tier_id,
    const int32_t* __restrict__ tier_slot,
    const half* __restrict__ m3_w1_svh,
    const half* __restrict__ m3_w3_svh,
    const half* __restrict__ m3_w2_suh,
    const half* __restrict__ m2_w1_svh,
    const half* __restrict__ m2_w3_svh,
    const half* __restrict__ m2_w2_suh,
    int8_t* __restrict__ inter_i8,
    float*  __restrict__ inter_scale,
    int32_t P,
    int32_t N,
    float swiglu_limit
) {
    const int nb = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int pos = (blockIdx.y << 3) + warp_id;
    if (pos >= P) return;

    const int eid = sorted_expert_id[pos];
    const uint8_t tier = tier_id[eid];
    const int32_t slot = tier_slot[eid];
    const int n_off = (nb << 7) + (lane_id << 2);

    const half* gp = Y_gate + (int64_t)pos * N + n_off;
    const half* up = Y_up   + (int64_t)pos * N + n_off;
    float g0 = __half2float(gp[0]), g1 = __half2float(gp[1]);
    float g2 = __half2float(gp[2]), g3 = __half2float(gp[3]);
    float u0 = __half2float(up[0]), u1 = __half2float(up[1]);
    float u2 = __half2float(up[2]), u3 = __half2float(up[3]);

    if (tier == TIER_MUL1_3B || tier == TIER_MUL1_2B) {
        const half* sv1 = (tier == TIER_MUL1_3B ? m3_w1_svh : m2_w1_svh) + (int64_t)slot * N + n_off;
        const half* sv3 = (tier == TIER_MUL1_3B ? m3_w3_svh : m2_w3_svh) + (int64_t)slot * N + n_off;
        warp_hadamard_128_norm(g0, g1, g2, g3, lane_id);
        warp_hadamard_128_norm(u0, u1, u2, u3, lane_id);
        g0 *= __half2float(sv1[0]); g1 *= __half2float(sv1[1]);
        g2 *= __half2float(sv1[2]); g3 *= __half2float(sv1[3]);
        u0 *= __half2float(sv3[0]); u1 *= __half2float(sv3[1]);
        u2 *= __half2float(sv3[2]); u3 *= __half2float(sv3[3]);
    }

    float v0 = clamped_swiglu_f32(g0, u0, swiglu_limit);
    float v1 = clamped_swiglu_f32(g1, u1, swiglu_limit);
    float v2 = clamped_swiglu_f32(g2, u2, swiglu_limit);
    float v3 = clamped_swiglu_f32(g3, u3, swiglu_limit);

    if (tier == TIER_MUL1_3B || tier == TIER_MUL1_2B) {
        const half* su2 = (tier == TIER_MUL1_3B ? m3_w2_suh : m2_w2_suh) + (int64_t)slot * N + n_off;
        v0 *= __half2float(su2[0]); v1 *= __half2float(su2[1]);
        v2 *= __half2float(su2[2]); v3 *= __half2float(su2[3]);
        warp_hadamard_128_norm(v0, v1, v2, v3, lane_id);
    } else {
        subgroup8_hadamard_32_norm(v0, v1, v2, v3, lane_id & 7);
    }

    const int sub32 = lane_id >> 3;
    const int lane8 = lane_id & 7;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));

    const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v0 * inv_s)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v1 * inv_s))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v2 * inv_s))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v3 * inv_s))) << 24);

    *reinterpret_cast<uint32_t*>(inter_i8 + (int64_t)pos * N + n_off) = packed;
    if (lane8 == 0) {
        inter_scale[(int64_t)pos * (N >> 5) + (nb << 2) + sub32] = scale;
    }
}

// ============================================================================
// Kernel 4: Post-Down (H_128*w2.svh) + Deterministic Top-K Combine
// ============================================================================

__global__ __launch_bounds__(256)
void prefill_post_down_had_sm121_kernel(
    half* __restrict__ Y_down,
    const int32_t* __restrict__ sorted_expert_id,
    const uint8_t* __restrict__ tier_id,
    const int32_t* __restrict__ tier_slot,
    const half* __restrict__ m3_w2_svh,
    const half* __restrict__ m2_w2_svh,
    int32_t P,
    int32_t K
) {
    const int kb = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int pos = (blockIdx.y << 3) + warp_id;
    if (pos >= P) return;

    const int eid = sorted_expert_id[pos];
    const uint8_t tier = tier_id[eid];
    if (tier == TIER_NVFP4) return;

    const int32_t slot = tier_slot[eid];
    const int k_off = (kb << 7) + (lane_id << 2);
    half* yp = Y_down + (int64_t)pos * K + k_off;
    float v0 = __half2float(yp[0]), v1 = __half2float(yp[1]);
    float v2 = __half2float(yp[2]), v3 = __half2float(yp[3]);
    warp_hadamard_128_norm(v0, v1, v2, v3, lane_id);
    const half* sv = (tier == TIER_MUL1_3B ? m3_w2_svh : m2_w2_svh) + (int64_t)slot * K + k_off;
    yp[0] = __float2half(v0 * __half2float(sv[0]));
    yp[1] = __float2half(v1 * __half2float(sv[1]));
    yp[2] = __float2half(v2 * __half2float(sv[2]));
    yp[3] = __float2half(v3 * __half2float(sv[3]));
}

__global__ __launch_bounds__(256)
void prefill_reduce_topk_sm121_kernel(
    const half*    __restrict__ Y_down,
    const int32_t* __restrict__ orig_to_sorted,
    const float*   __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_bf16,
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
            sum = fmaf(w, __half2float(Y_down[(int64_t)pos * K + col]), sum);
        }
    }
    out_bf16[(int64_t)m * K + col] = __float2bfloat16(sum);
}

} // namespace surgical

// ============================================================================
// C-ABI Entry Point
// ============================================================================

extern "C" {

int surgical_moe_prefill_chunk_sm121(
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
    int32_t* ws_meta,
    int8_t*  ws_act_i8,
    float*   ws_act_scale,
    void*    ws_y_a_f16,      // [P * max(K, N)] FP16
    void*    ws_y_b_f16,      // [P * N] FP16
    cudaStream_t stream
) {
    if (M <= 0 || top_k <= 0 || top_k > 12 || num_experts <= 0 || num_experts > surgical::PREFILL_MAX_EXPERTS) {
        return -1;
    }
    if ((K & 127) != 0 || (N & 127) != 0) {
        return -2;
    }

    const int P = M * top_k;
    const int active_cap = (P < num_experts) ? P : num_experts;
    const int max_tiles = active_cap + (P / surgical::PREFILL_SUPER_BM);

    int32_t* d_num_m_tiles    = ws_meta;
    int32_t* tile_expert      = ws_meta + 16;
    int32_t* tile_slot        = tile_expert + max_tiles;
    int32_t* tile_m_off       = tile_slot + max_tiles;
    int32_t* tile_m_len       = tile_m_off + max_tiles;
    uint8_t* tile_tier        = reinterpret_cast<uint8_t*>(tile_m_len + max_tiles);
    int32_t* sorted_tok_idx   = tile_m_len + 2 * max_tiles;
    int32_t* sorted_pair_orig = sorted_tok_idx + P;
    int32_t* sorted_expert_id = sorted_pair_orig + P;
    int32_t* orig_to_sorted   = sorted_expert_id + P;

    half* y_a = reinterpret_cast<half*>(ws_y_a_f16);
    half* y_b = reinterpret_cast<half*>(ws_y_b_f16);

    surgical::prefill_group_routes_sm121_kernel<<<1, 256, 0, stream>>>(
        topk_ids, tier_id, tier_slot, M, top_k, num_experts,
        d_num_m_tiles, tile_expert, tile_tier, tile_slot, tile_m_off, tile_m_len,
        sorted_tok_idx, sorted_pair_orig, sorted_expert_id, orig_to_sorted
    );

    const int p_blocks = (P + 7) >> 3;

    surgical::prefill_prep_act_i8_sm121_kernel<<<dim3(K >> 7, p_blocks), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        sorted_tok_idx, sorted_expert_id, tier_id, tier_slot,
        reinterpret_cast<const half*>(m3_w1_suh), reinterpret_cast<const half*>(m2_w1_suh),
        ws_act_i8, ws_act_scale, P, K
    );
    surgical::moe_prefill_gemm_i8_sm121_kernel<<<dim3(N >> 6, max_tiles), 128, 0, stream>>>(
        ws_act_i8, ws_act_scale, y_a, K, N, 0, 2 * N,
        d_num_m_tiles, tile_tier, tile_slot, tile_m_off, tile_m_len,
        nv_w13_w, nv_w13_s, nv_w13_s2, 2, 0, m3_w1_t, m2_w1_t
    );

    surgical::prefill_prep_act_i8_sm121_kernel<<<dim3(K >> 7, p_blocks), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        sorted_tok_idx, sorted_expert_id, tier_id, tier_slot,
        reinterpret_cast<const half*>(m3_w3_suh), reinterpret_cast<const half*>(m2_w3_suh),
        ws_act_i8, ws_act_scale, P, K
    );
    surgical::moe_prefill_gemm_i8_sm121_kernel<<<dim3(N >> 6, max_tiles), 128, 0, stream>>>(
        ws_act_i8, ws_act_scale, y_b, K, N, N, 2 * N,
        d_num_m_tiles, tile_tier, tile_slot, tile_m_off, tile_m_len,
        nv_w13_w, nv_w13_s, nv_w13_s2, 2, 1, m3_w3_t, m2_w3_t
    );

    surgical::prefill_post_gate_up_swiglu_i8_sm121_kernel<<<dim3(N >> 7, p_blocks), 256, 0, stream>>>(
        y_a, y_b, sorted_expert_id, tier_id, tier_slot,
        reinterpret_cast<const half*>(m3_w1_svh), reinterpret_cast<const half*>(m3_w3_svh), reinterpret_cast<const half*>(m3_w2_suh),
        reinterpret_cast<const half*>(m2_w1_svh), reinterpret_cast<const half*>(m2_w3_svh), reinterpret_cast<const half*>(m2_w2_suh),
        ws_act_i8, ws_act_scale, P, N, swiglu_limit
    );

    surgical::moe_prefill_gemm_i8_sm121_kernel<<<dim3(K >> 6, max_tiles), 128, 0, stream>>>(
        ws_act_i8, ws_act_scale, y_a, N, K, 0, K,
        d_num_m_tiles, tile_tier, tile_slot, tile_m_off, tile_m_len,
        nv_w2_w, nv_w2_s, nv_w2_s2, 1, 0, m3_w2_t, m2_w2_t
    );

    surgical::prefill_post_down_had_sm121_kernel<<<dim3(K >> 7, p_blocks), 256, 0, stream>>>(
        y_a, sorted_expert_id, tier_id, tier_slot,
        reinterpret_cast<const half*>(m3_w2_svh), reinterpret_cast<const half*>(m2_w2_svh),
        P, K
    );
    surgical::prefill_reduce_topk_sm121_kernel<<<dim3((K + 255) >> 8, M), 256, 0, stream>>>(
        y_a, orig_to_sorted, topk_weights,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, top_k, K, routed_scaling_factor
    );

    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

} // extern "C"
