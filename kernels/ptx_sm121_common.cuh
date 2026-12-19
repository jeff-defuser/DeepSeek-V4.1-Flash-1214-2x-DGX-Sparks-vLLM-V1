/*
 * Surgical V3-DSV41 — SM121a (Blackwell GB10) PTX & Register Math Primitives
 * Copyright 2026 Jeff (@jeff-defuser) and Contributors.
 * Licensed under the Apache License, Version 2.0 (Clean-Room).
 *
 * Implements:
 *   - Per-expert tier identifiers: TIER_NVFP4 (0), TIER_MUL1_3B (1), TIER_MUL1_2B (2)
 *   - Bit-exact EXL3 MUL1 procedural codebook decode (0x83DCD12D + __dp4a + __hfma2;
 *     math spec attributed to MIT-licensed turboderp-org/exllamav3 in NOTICE)
 *   - Tail-biting trellis 16x16 tile bit-window unpack for K=3 (3.0b) and K=2 (2.0b)
 *   - Native sm_121a / exact register E2M1 FP4 & E4M3 FP8 decode for NVFP4
 *   - Zero-SMEM register Walsh-Hadamard transform H_128 / sqrt(128) (40 cycles/warp)
 *   - Exact DeepSeek-V4.1 clamped SwiGLU (swiglu_limit = 10.0)
 *   - Z3-proved bank-conflict-free 128B SMEM XOR swizzle & sm_121a INT8/FP16 MMA wrappers
 */

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace surgical {

// Per-expert quantization tier IDs (matches vllm_ext/surgical_moe_quant.py)
enum TierId : uint8_t {
    TIER_NVFP4   = 0,  // E2M1 packed u8 + 1x16 E4M3 scale + FP32 global scale_2
    TIER_MUL1_3B = 1,  // EXL3 K=3 MUL1 trellis int16 [K/16, N/16, 48] + fp16 suh/svh
    TIER_MUL1_2B = 2,  // EXL3 K=2 MUL1 trellis int16 [K/16, N/16, 32] + fp16 suh/svh
};

static constexpr uint32_t MUL1_MULT       = 0x83DCD12Du;
static constexpr float    INV_SQRT_128    = 0.08838834764831845f; // 1.0 / sqrt(128)
static constexpr float    INV_SQRT_32     = 0.1767766952966369f;  // 1.0 / sqrt(32)
static constexpr float    MUL1_MAX_ABS    = 3.46f;                // exact max <= 3.452
static constexpr float    MUL1_I8_SCALE   = 127.0f / MUL1_MAX_ABS;
static constexpr float    MUL1_I8_DEQUANT = MUL1_MAX_ABS / 127.0f;

// ============================================================================
// 1. Z3-Proved Bank-Conflict-Free 128-Byte SMEM XOR Swizzle
// ============================================================================
// Row width = 128 bytes = 8 chunks of 16 bytes (int4) = 32 x 32-bit SMEM banks.
// Physical 16-byte chunk index = c ^ (row & 7), which is a bijection on {0..7}
// across both rows (for vertical ld/mma access) and columns (for horizontal stores).

__device__ __forceinline__ int smem_swizzle_chunk(int row, int chunk16) {
    return chunk16 ^ (row & 7);
}

__device__ __forceinline__ int smem_swizzle_u32_offset(int row, int u32_col) {
    // u32_col in [0, 31] -> chunk16 = u32_col >> 2, sub = u32_col & 3
    int c_phys = (u32_col >> 2) ^ (row & 7);
    return (row << 5) | (c_phys << 2) | (u32_col & 3);
}

__device__ __forceinline__ int smem_swizzle_byte_offset(int row, int byte_col) {
    // byte_col in [0, 127] -> chunk16 = byte_col >> 4, sub = byte_col & 15
    int c_phys = (byte_col >> 4) ^ (row & 7);
    return (row << 7) | (c_phys << 4) | (byte_col & 15);
}

// ============================================================================
// 2. Exact EXL3 MUL1 Procedural Codebook & Tail-Biting Trellis Unpack
// ============================================================================

__device__ __forceinline__ half2 decode_mul1_pair(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xFFFFu) * MUL1_MULT;
    uint32_t x1 = (w1 & 0xFFFFu) * MUL1_MULT;
    constexpr uint32_t acc = 0x6400u; // fp16 1024.0 .. 2047.0
    uint32_t s0 = __dp4a(x0, 0x01010101u, acc);
    uint32_t s1 = __dp4a(x1, 0x01010101u, acc);
    uint32_t packed = __byte_perm(s0, s1, 0x5410u);
    half2 h01 = *reinterpret_cast<const half2*>(&packed);
    constexpr uint32_t k_inv_u  = 0x1eee1eeeu; // 1 / 147.7 in fp16x2
    constexpr uint32_t k_bias_u = 0xc931c931u; // (-1024 - 510) / 147.7 in fp16x2
    return __hfma2(
        h01,
        *reinterpret_cast<const half2*>(&k_inv_u),
        *reinterpret_cast<const half2*>(&k_bias_u)
    );
}

__device__ __forceinline__ uint32_t funnel_shr64(uint32_t lo_b, uint32_t hi_a, int shift) {
    uint64_t merged = (static_cast<uint64_t>(hi_a) << 32) | static_cast<uint64_t>(lo_b);
    return static_cast<uint32_t>(merged >> shift);
}

// Unpack 8 half weights for `lane_id` (0..31) from a single 16x16 trellis tile stored as
// `words = K_BITS * 8` uint32_t words (24 uint32 for K=3, 16 uint32 for K=2).
// Output mapping matches TensorCore m16n8k16 operand-B layout directly:
//   r0 = (lane_id & 3) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9
//   c0 = (lane_id >> 2),    c1 = c0 + 8
//   f0_01 = (W[r0, c0], W[r1, c0]), f0_23 = (W[r2, c0], W[r3, c0])
//   f1_01 = (W[r0, c1], W[r1, c1]), f1_23 = (W[r2, c1], W[r3, c1])
template <int K_BITS>
__device__ __forceinline__ void unpack_mul1_tile_8(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    half2& f0_01,
    half2& f0_23,
    half2& f1_01,
    half2& f1_23
) {
    static_assert(K_BITS == 2 || K_BITS == 3, "Only K=2 and K=3 MUL1 supported");
    constexpr int WORDS = K_BITS * 8; // 16 for K=2, 24 for K=3
    const int t_offset = lane_id << 3;
    const int b1 = (t_offset + 257) * K_BITS;
    const int b0 = b1 - 16;
    const int b2 = b1 + 7 * K_BITS;
    const int i0 = b0 >> 5;
    const int i2 = (b2 - 1) >> 5;
    const int s2 = (-b2) & 31;

    const int idx0 = (i0 >= WORDS) ? (i0 - WORDS) : i0;
    const int idx2 = (i2 >= WORDS) ? (i2 - WORDS) : i2;
    const uint32_t a = tile_u32[idx0];
    const uint32_t b = tile_u32[idx2];

    const uint32_t u0 = __funnelshift_r(b, a, s2);
    if constexpr (K_BITS == 2) {
        // Total span = 16 + 7*2 = 30 bits <= 32: ALL 8 windows come from ONE funnel shift!
        const uint32_t w7 = u0;
        const uint32_t w6 = u0 >> 2;
        const uint32_t w5 = u0 >> 4;
        const uint32_t w4 = u0 >> 6;
        const uint32_t w3 = u0 >> 8;
        const uint32_t w2 = u0 >> 10;
        const uint32_t w1 = u0 >> 12;
        const uint32_t w0 = u0 >> 14;
        f0_01 = decode_mul1_pair(w0, w1);
        f0_23 = decode_mul1_pair(w2, w3);
        f1_01 = decode_mul1_pair(w4, w5);
        f1_23 = decode_mul1_pair(w6, w7);
    } else {
        // K_BITS == 3: w7..w2 span 31 bits <= 32 (all from u0!); w1..w0 from ONE 2nd shift u1!
        const uint32_t w7 = u0;
        const uint32_t w6 = u0 >> 3;
        const uint32_t w5 = u0 >> 6;
        const uint32_t w4 = u0 >> 9;
        const uint32_t w3 = u0 >> 12;
        const uint32_t w2 = u0 >> 15;
        const uint32_t u1 = funnel_shr64(b, a, s2 + 18);
        const uint32_t w1 = u1;
        const uint32_t w0 = u1 >> 3;
        f0_01 = decode_mul1_pair(w0, w1);
        f0_23 = decode_mul1_pair(w2, w3);
        f1_01 = decode_mul1_pair(w4, w5);
        f1_23 = decode_mul1_pair(w6, w7);
    }
}

// ============================================================================
// 3. NVFP4 (OCP E2M1 x E4M3 x FP32) Fast Register Decode
// ============================================================================

__device__ __forceinline__ uint16_t decode_e2m1_to_f16_bits(uint32_t nib) {
    // Exact OCP E2M1 magnitudes in FP16 high byte (low byte is always 0x00!):
    // 0:0x00(0.0), 1:0x38(0.5), 2:0x3C(1.0), 3:0x3E(1.5),
    // 4:0x40(2.0), 5:0x42(3.0), 6:0x44(4.0), 7:0x46(6.0); bit3 = sign
    constexpr uint64_t MAG_HI_LUT = 0x464442403E3C3800ULL;
    const uint32_t hi_byte = static_cast<uint32_t>((MAG_HI_LUT >> ((nib & 7u) << 3)) & 0xFFu);
    const uint32_t sign    = (nib & 8u) << 12;
    return static_cast<uint16_t>((hi_byte << 8) | sign);
}

__device__ __forceinline__ half2 decode_e2m1x2_to_h2(uint8_t packed_byte) {
    const uint32_t lo = decode_e2m1_to_f16_bits(packed_byte & 0xFu);
    const uint32_t hi = decode_e2m1_to_f16_bits((packed_byte >> 4) & 0xFu);
    const uint32_t h2 = lo | (hi << 16);
    return *reinterpret_cast<const half2*>(&h2);
}

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t raw) {
    __nv_fp8_e4m3 f8;
    f8.__x = raw;
    return static_cast<float>(f8);
}

// ============================================================================
// 4. Zero-SMEM Register Walsh-Hadamard Transform (H_128 / sqrt(128))
// ============================================================================
// Each warp (32 lanes) holds 4 contiguous floats per lane:
//   lane l holds elements [4*l, 4*l + 1, 4*l + 2, 4*l + 3] of a 128-vector.
// Computes exact orthonormal Sylvester H_128 / sqrt(128) in-place in registers.

__device__ __forceinline__ void warp_hadamard_128_norm(
    float& v0, float& v1, float& v2, float& v3, int lane_id
) {
    // 4-point local butterfly (bits 0 and 1)
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

    // 32-point warp shuffle butterfly (bits 2..6)
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float s = (lane_id & mask) ? -1.0f : 1.0f;
        v0 = fmaf(v0, s, __shfl_xor_sync(0xFFFFFFFFu, v0, mask));
        v1 = fmaf(v1, s, __shfl_xor_sync(0xFFFFFFFFu, v1, mask));
        v2 = fmaf(v2, s, __shfl_xor_sync(0xFFFFFFFFu, v2, mask));
        v3 = fmaf(v3, s, __shfl_xor_sync(0xFFFFFFFFu, v3, mask));
    }

    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;
}

// 8-lane Randomized Orthogonal Hadamard (D * H_32 / sqrt(32)) in registers:
// Applies balanced deterministic +/-1 sign mask D before H_32 to eliminate DC spikes
// on skewed post-SwiGLU activations while preserving exact inner product (D*H)^T(D*H) = I.
__device__ __forceinline__ void subgroup8_hadamard_32_norm(
    float& v0, float& v1, float& v2, float& v3, int lane8
) {
    constexpr uint32_t SIGN_MASK = 0x6996A55Au;
    const uint32_t m4 = (SIGN_MASK >> (lane8 << 2)) & 0xFu;
    if (m4 & 1u) v0 = -v0;
    if (m4 & 2u) v1 = -v1;
    if (m4 & 4u) v2 = -v2;
    if (m4 & 8u) v3 = -v3;

    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

    #pragma unroll
    for (int mask = 1; mask < 8; mask <<= 1) {
        const float s = (lane8 & mask) ? -1.0f : 1.0f;
        v0 = fmaf(v0, s, __shfl_xor_sync(0xFFFFFFFFu, v0, mask, 8));
        v1 = fmaf(v1, s, __shfl_xor_sync(0xFFFFFFFFu, v1, mask, 8));
        v2 = fmaf(v2, s, __shfl_xor_sync(0xFFFFFFFFu, v2, mask, 8));
        v3 = fmaf(v3, s, __shfl_xor_sync(0xFFFFFFFFu, v3, mask, 8));
    }

    v0 *= INV_SQRT_32;
    v1 *= INV_SQRT_32;
    v2 *= INV_SQRT_32;
    v3 *= INV_SQRT_32;
}

// ============================================================================
// 5. Exact DeepSeek-V4.1 Clamped SwiGLU (swiglu_limit = 10.0)
// ============================================================================
// Matches vllm/model_executor/layers/fused_moe/activation.py:
//   gate = clamp(g, max=limit)
//   up   = clamp(u, min=-limit, max=limit)
//   out  = silu(gate) * up

__device__ __forceinline__ float clamped_swiglu_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float sig = 1.0f / (1.0f + __expf(-g));
    return (g * sig) * u;
}

// ============================================================================
// 6. TensorCore MMA Wrappers (sm_121a)
// ============================================================================

// FP16 A/B -> FP32 C/D: m16n8k16 (native match to MUL1 B-fragment layout)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// INT8 (s8) A/B -> INT32 C/D: m16n8k32 (high-throughput prefill TensorCore MMA)
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ int8_t quant_f32_to_i8(float v) {
    int q = __float2int_rn(v);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

// ============================================================================
// 7. Async 16-Byte Global -> Shared Copy (cp.async.cg, sm_80+ / sm_121a)
// ============================================================================

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_src)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

} // namespace surgical
