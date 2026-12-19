/*
 * Surgical V3-DSV41 — Clean-Room SM121a Block-Scaled 8-bit TP=2 Prefill All-Reduce
 * Copyright 2026 Jeff (@jeff-defuser) and Contributors.
 * Licensed under the Apache License, Version 2.0 (Clean-Room, Apache-2.0).
 *
 * Compresses BF16 activations [M, H] (M >= 256, H % 32 == 0) into a single flat
 * packed uint8_t buffer per rank:
 *   - Section 0 [0 .. M*H):          int8_t  q[M, H]       (1 byte/elem, symmetric [-127, 127])
 *   - Section 1 [M*H .. packed_sz):  half    s[M, H / 32]  (2 bytes per 32-elem block)
 * Total wire bytes per rank = M * (H + H / 16) = 0.53125 * (2 * M * H) -> 1.882x wire reduction!
 *
 * After a single TP=2 dual-rail CX7 `all_gather` into recv_buf[2, packed_sz]:
 *   Both Rank 0 and Rank 1 execute the exact same `cx7_dequant_sum_block32_i8_sm121_kernel`
 *   computing `out[m, h] = bf16(fmaf(float(q0), float(s0), float(q1) * float(s1)))`.
 *   This guarantees 100% BIT-IDENTICAL outputs on Rank 0 and Rank 1 (zero TP divergence!)
 *   and 0 register spills / 0 stack frame on sm_121a.
 */

#include "ptx_sm121_common.cuh"

namespace surgical {

// 256 threads = 32 subgroups of 8 lanes; each 8-lane subgroup processes one 32-elem block
// (4 contiguous BF16 elements per lane -> 1024 elements per CTA).
__global__ __launch_bounds__(256)
void cx7_quant_pack_block32_i8_sm121_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int8_t*              __restrict__ q_out,
    half*                __restrict__ s_out,
    int32_t M,
    int32_t H
) {
    const int m = blockIdx.y;
    if (m >= M) return;

    const int tid   = threadIdx.x;
    const int lane8 = tid & 7;
    const int blk32 = (blockIdx.x << 5) + (tid >> 3); // global 32-elem block along H
    const int col   = (blk32 << 5) + (lane8 << 2);    // 4-element base column
    if (col >= H) return;

    const __nv_bfloat16* xp = x_bf16 + (int64_t)m * H + col;
    // Vectorized 8-byte load (4 contiguous BF16 values)
    const uint2 raw = *reinterpret_cast<const uint2*>(xp);
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);

    const float v0 = __bfloat162float(__low2bfloat16(b01));
    const float v1 = __bfloat162float(__high2bfloat16(b01));
    const float v2 = __bfloat162float(__low2bfloat16(b23));
    const float v3 = __bfloat162float(__high2bfloat16(b23));

    // Exact 8-lane (32-element) absmax reduction
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));

    // Round-trip scale through FP16 BEFORE quantizing so quantizer uses exact dequant scale!
    const float s_raw = fminf(amax * (1.0f / 127.0f), 65504.0f);
    const half  h_sc  = __float2half(amax > 1e-12f ? s_raw : 0.0f);
    const float s_rt  = __half2float(h_sc);
    const float inv_s = (s_rt > 0.0f) ? (1.0f / s_rt) : 0.0f;

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v0 * inv_s)))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v1 * inv_s))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v2 * inv_s))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(quant_f32_to_i8(v3 * inv_s))) << 24);

    *reinterpret_cast<uint32_t*>(q_out + (int64_t)m * H + col) = packed;
    if (lane8 == 0) {
        s_out[(int64_t)m * (H >> 5) + blk32] = h_sc;
    }
}

__global__ __launch_bounds__(256)
void cx7_dequant_sum_block32_i8_sm121_kernel(
    const int8_t* __restrict__ q0_in,
    const half*   __restrict__ s0_in,
    const int8_t* __restrict__ q1_in,
    const half*   __restrict__ s1_in,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t M,
    int32_t H
) {
    const int m = blockIdx.y;
    if (m >= M) return;

    const int tid   = threadIdx.x;
    const int lane8 = tid & 7;
    const int blk32 = (blockIdx.x << 5) + (tid >> 3);
    const int col   = (blk32 << 5) + (lane8 << 2);
    if (col >= H) return;

    const int64_t q_off = (int64_t)m * H + col;
    const int64_t s_off = (int64_t)m * (H >> 5) + blk32;

    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(q0_in + q_off);
    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(q1_in + q_off);
    const float sc0   = __half2float(s0_in[s_off]);
    const float sc1   = __half2float(s1_in[s_off]);

    const float q0_0 = static_cast<float>(static_cast<int8_t>(p0 & 0xFFu));
    const float q0_1 = static_cast<float>(static_cast<int8_t>((p0 >> 8) & 0xFFu));
    const float q0_2 = static_cast<float>(static_cast<int8_t>((p0 >> 16) & 0xFFu));
    const float q0_3 = static_cast<float>(static_cast<int8_t>((p0 >> 24) & 0xFFu));

    const float q1_0 = static_cast<float>(static_cast<int8_t>(p1 & 0xFFu));
    const float q1_1 = static_cast<float>(static_cast<int8_t>((p1 >> 8) & 0xFFu));
    const float q1_2 = static_cast<float>(static_cast<int8_t>((p1 >> 16) & 0xFFu));
    const float q1_3 = static_cast<float>(static_cast<int8_t>((p1 >> 24) & 0xFFu));

    // Exact commutative-identical rank0 + rank1 sum on both ranks
    const __nv_bfloat162 y01 = __floats2bfloat162_rn(
        fmaf(q0_0, sc0, q1_0 * sc1),
        fmaf(q0_1, sc0, q1_1 * sc1)
    );
    const __nv_bfloat162 y23 = __floats2bfloat162_rn(
        fmaf(q0_2, sc0, q1_2 * sc1),
        fmaf(q0_3, sc0, q1_3 * sc1)
    );

    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&y01);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&y23);
    *reinterpret_cast<uint2*>(y_bf16 + q_off) = out_u2;
}

} // namespace surgical

extern "C" {

int surgical_cx7_quant_pack_i8_sm121(
    const void* x_bf16,
    void*       packed_u8,
    int32_t     M,
    int32_t     H,
    cudaStream_t stream
) {
    if (M <= 0 || H <= 0 || (H & 31) != 0) return -1;
    const int64_t q_bytes = (int64_t)M * H;
    int8_t* q_ptr = reinterpret_cast<int8_t*>(packed_u8);
    half*   s_ptr = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(packed_u8) + q_bytes);
    const dim3 grid((H + 1023) >> 10, M);
    surgical::cx7_quant_pack_block32_i8_sm121_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), q_ptr, s_ptr, M, H
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int surgical_cx7_dequant_sum_i8_sm121(
    const void* gathered_u8,
    void*       y_bf16,
    int32_t     M,
    int32_t     H,
    cudaStream_t stream
) {
    if (M <= 0 || H <= 0 || (H & 31) != 0) return -1;
    const int64_t q_bytes    = (int64_t)M * H;
    const int64_t s_bytes    = (int64_t)M * (H >> 5) * 2;
    const int64_t rank_bytes = q_bytes + s_bytes;
    const uint8_t* r0 = reinterpret_cast<const uint8_t*>(gathered_u8);
    const uint8_t* r1 = r0 + rank_bytes;
    const dim3 grid((H + 1023) >> 10, M);
    surgical::cx7_dequant_sum_block32_i8_sm121_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(r0),
        reinterpret_cast<const half*>(r0 + q_bytes),
        reinterpret_cast<const int8_t*>(r1),
        reinterpret_cast<const half*>(r1 + q_bytes),
        reinterpret_cast<__nv_bfloat16*>(y_bf16),
        M,
        H
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} // extern "C"
