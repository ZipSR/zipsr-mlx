// Copyright 2026 A2O Labs (Apache-2.0).
// Metal 3.1 compute shaders for ZipSR-MLX Stage-0 (Mac mini M4 16GB, macOS 14+).
// Matches canonical reference semantics bit-for-bit:
//   - Random123 Philox-4x32-7 using native <metal_integer> mulhi(uint, uint)
//   - IEEE-754 FP32 -> BF16 unbiased stochastic rounding preserving +-0, subnormals, +-Inf, NaN
//   - Block-128 row-wise symmetric INT8-RTN (ties-to-even rint) + UE8M0 (amax==0 -> 127 sentinel)
//   - Block-128 NF4 + Dyn4 division-free ZipSR-AdamW BF16-SR step

#include <metal_stdlib>
#include <metal_integer>
#include <metal_math>

using namespace metal;
#pragma STDC FP_CONTRACT OFF

constant uint PHILOX_M0 = 0xD2511F53u;
constant uint PHILOX_M1 = 0xCD9E8D57u;
constant uint PHILOX_W0 = 0x9E3779B9u;
constant uint PHILOX_W1 = 0xBB67AE85u;

constant float F32_MIN_NORMAL = 1.1754943508222875e-38f;   // 2^-126 (UE8M0 byte 1)
constant float E8M0_MIN_SCALE = 5.877471754111438e-39f;    // 2^-127 (UE8M0 byte 0)
constant float F32_POW2_127   = 1.7014118346046923e38f;    // 2^+127 (FTZ-safe inverse of 2^-127)
constant float GUARDED_ABSMAX_EPS = 1e-12f;
constant float FP32_MAX_VAL = 3.4028234663852886e38f;
constant float MUON_NORMAL_AMAX_THRESH = 7.464389127721526e-37f;  // 127 * 2^-127

constant float NF4_LEVELS[16] = {
    -1.0f, -0.6961928f, -0.5250731f, -0.3949175f,
    -0.2844414f, -0.1847734f, -0.09105f, 0.0f,
    0.0795803f, 0.1609302f, 0.2461123f, 0.3379152f,
    0.4407098f, 0.562617f, 0.7229568f, 1.0f
};

constant float NF4_MIDPOINTS[15] = {
    -0.848096371f, -0.610632956f, -0.4599953f, -0.33967945f,
    -0.234607399f, -0.137911707f, -0.0455249995f, 0.0397901498f,
    0.120255247f, 0.203521252f, 0.292013764f, 0.389312506f,
    0.501663387f, 0.64278692f, 0.861478388f
};

constant float DYN4_LEVELS[16] = {
    0.0f, 0.00325f, 0.00775f, 0.02125f,
    0.04375f, 0.06625f, 0.08875f, 0.15625f,
    0.26875f, 0.38125f, 0.49375f, 0.60625f,
    0.71875f, 0.83125f, 0.94375f, 1.0f
};

constant float SQRT_DYN4_LEVELS[16] = {
    0.0f, 0.0570087731f, 0.0880340859f, 0.145773798f,
    0.209165007f, 0.257390767f, 0.297909379f, 0.395284712f,
    0.51841104f, 0.617454469f, 0.702673495f, 0.778620601f,
    0.847791255f, 0.911729097f, 0.971467972f, 1.0f
};

constant float INV_DSQRT_DYN4[16] = {
    17.5411606f, 32.2317467f, 17.3191032f, 15.7750578f,
    20.7358055f, 24.6800156f, 10.2695408f, 8.12173939f,
    10.0965805f, 11.7344685f, 13.1670589f, 14.4569979f,
    15.6401901f, 16.7395191f, 35.0483322f, 0.0f
};

inline uint4 philox4x32_7(uint seed_lo, uint seed_hi, uint c0, uint c1, uint c2, uint c3, uint n_rounds) {
    uint k0 = seed_lo;
    uint k1 = seed_hi;
    uint ctr0 = c0;
    uint ctr1 = c1;
    uint ctr2 = c2;
    uint ctr3 = c3;
    for (uint r = 0u; r < n_rounds; ++r) {
        uint hi0 = mulhi(ctr0, PHILOX_M0);
        uint lo0 = ctr0 * PHILOX_M0;
        uint hi1 = mulhi(ctr2, PHILOX_M1);
        uint lo1 = ctr2 * PHILOX_M1;
        ctr0 = hi1 ^ ctr1 ^ k0;
        ctr1 = lo1;
        ctr2 = hi0 ^ ctr3 ^ k1;
        ctr3 = lo0;
        if (r + 1u < n_rounds) {
            k0 += PHILOX_W0;
            k1 += PHILOX_W1;
        }
    }
    return uint4(ctr0, ctr1, ctr2, ctr3);
}

inline uint4 philox4x32_7_unrolled(uint seed_lo, uint seed_hi, uint c0, uint c1, uint c2, uint c3) {
    uint k0 = seed_lo, k1 = seed_hi;
    uint ctr0 = c0, ctr1 = c1, ctr2 = c2, ctr3 = c3;
    #pragma unroll
    for (uint r = 0u; r < 7u; ++r) {
        uint hi0 = mulhi(ctr0, PHILOX_M0), lo0 = ctr0 * PHILOX_M0;
        uint hi1 = mulhi(ctr2, PHILOX_M1), lo1 = ctr2 * PHILOX_M1;
        ctr0 = hi1 ^ ctr1 ^ k0; ctr1 = lo1;
        ctr2 = hi0 ^ ctr3 ^ k1; ctr3 = lo0;
        if (r < 6u) { k0 += PHILOX_W0; k1 += PHILOX_W1; }
    }
    return uint4(ctr0, ctr1, ctr2, ctr3);
}

inline ushort fp32_to_bf16_sr_u16(float x_f32, uint r16) {
    uint bits = as_type<uint>(x_f32);
    uint exp_bits = (bits >> 23u) & 0xFFu;
    bool is_special = (exp_bits == 255u);
    if (is_special) {
        bool is_nan = ((bits & 0x007FFFFFu) != 0u);
        uint top16 = (bits >> 16u) & 0xFFFFu;
        return ushort(is_nan ? (top16 | 0x0040u) : top16);
    }
    uint mag_bits = bits & 0x7FFFFFFFu;
    bool can_add = (mag_bits < 0x7F7F0000u);
    uint noise = r16 & 0xFFFFu;
    uint added = can_add ? (bits + noise) : bits;
    uint trunc = added & 0xFFFF0000u;
    float rounded = as_type<float>(trunc);
    uint final_bits = as_type<uint>(rounded);
    return ushort((final_bits >> 16u) & 0xFFFFu);
}

inline ushort fp32_to_bf16_rtn_u16(float x_f32) {
    uint bits = as_type<uint>(x_f32);
    bool is_nan = ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
    if (is_nan) {
        return ushort(((bits >> 16u) | 0x0040u) & 0xFFFFu);
    }
    uint round_bias = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort(((bits + round_bias) >> 16u) & 0xFFFFu);
}

inline float bf16_u16_to_fp32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline float load_grad_f32(float v) { return v; }
inline float load_grad_f32(ushort v) { return bf16_u16_to_fp32(v); }
inline uint load_grad_f32_bits(float v) { return as_type<uint>(v); }
inline uint load_grad_f32_bits(ushort v) { return uint(v) << 16u; }

inline float ties_to_even_rint(float x) {
    float f = floor(x);
    float diff = x - f;
    bool is_odd = ((int(f) & 1) != 0);
    return ((diff > 0.5f) || ((diff == 0.5f) && is_odd)) ? (f + 1.0f) : f;
}

inline float f32_from_bits_scaled24(uint bits) {
    uint abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits == 0u) {
        return 0.0f;
    }
    if (abs_bits < 0x00800000u) {
        float sign = ((bits & 0x80000000u) != 0u) ? -1.0f : 1.0f;
        return sign * float(abs_bits) * exp2(-125.0f);  // 2^24 * 2^-149
    }
    return as_type<float>(bits) * 16777216.0f;
}

inline uint quantize_nf4_rtn_code(float x, float inv_scale) {
    float y = clamp(x * inv_scale, -1.0f, 1.0f);
    uint ge3 = (y >= NF4_MIDPOINTS[7]) ? 1u : 0u;
    float t2 = ge3 ? NF4_MIDPOINTS[11] : NF4_MIDPOINTS[3];
    uint ge2 = (y >= t2) ? 1u : 0u;
    float t1 = ge3 ? (ge2 ? NF4_MIDPOINTS[13] : NF4_MIDPOINTS[9])
                   : (ge2 ? NF4_MIDPOINTS[5] : NF4_MIDPOINTS[1]);
    uint ge1 = (y >= t1) ? 1u : 0u;
    uint idx_base = (ge3 << 3u) | (ge2 << 2u) | (ge1 << 1u);
    uint ge0 = (y >= NF4_MIDPOINTS[idx_base]) ? 1u : 0u;
    return idx_base | ge0;
}

inline uint bracket_lo_15(float val, constant float* levels) {
    uint gt3 = (val > levels[8]) ? 1u : 0u;
    float t2 = gt3 ? levels[12] : levels[4];
    uint gt2 = (val > t2) ? 1u : 0u;
    float t1 = gt3 ? (gt2 ? levels[14] : levels[10])
                   : (gt2 ? levels[6] : levels[2]);
    uint gt1 = (val > t1) ? 1u : 0u;
    uint idx_base = (gt3 << 3u) | (gt2 << 2u) | (gt1 << 1u);
    uint gt0 = (val > levels[idx_base + 1u]) ? 1u : 0u;
    return idx_base | gt0;
}

inline uint quantize_nf4_sr_code(float x, float inv_scale, float u_rand) {
    float y = clamp(x * inv_scale, -1.0f, 1.0f);
    uint lo = bracket_lo_15(y, NF4_LEVELS);
    uint hi = lo + 1u;
    float lo_v = NF4_LEVELS[lo];
    float hi_v = NF4_LEVELS[hi];
    float span = max(hi_v - lo_v, 1e-30f);
    float prob_hi = clamp((y - lo_v) / span, 0.0f, 1.0f);
    return (u_rand < prob_hi) ? hi : lo;
}

inline uint dyn4_sr_quant_nodiv(
    float v_pos,
    float sqrt_v_bc2,
    float inv_den,
    float v_sc,
    float inv_v_sc,
    float scale_sqrt_bc2,
    float inv_scale_sqrt_bc2,
    float eps,
    float u_rand
) {
    float v_bar = clamp(v_pos * inv_v_sc, 0.0f, 1.0f);
    uint lo = bracket_lo_15(v_bar, DYN4_LEVELS);
    uint hi = lo + 1u;
    float lo_lvl = DYN4_LEVELS[lo];
    float hi_lvl = DYN4_LEVELS[hi];
    float sqrt_lo = SQRT_DYN4_LEVELS[lo];
    float sqrt_hi = SQRT_DYN4_LEVELS[hi];
    float inv_dsqrt = INV_DSQRT_DYN4[lo];
    float d_l = sqrt_lo * scale_sqrt_bc2 + eps;
    float d_r = sqrt_hi * scale_sqrt_bc2 + eps;
    float diff_r = sqrt_hi * scale_sqrt_bc2 - sqrt_v_bc2;
    float prob_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2;
    bool valid = (scale_sqrt_bc2 > 1e-30f) && (d_r > d_l);
    float prob_left = valid ? clamp(prob_raw, 0.0f, 1.0f) : 1.0f;
    bool at_lo = (v_bar <= lo_lvl) || ((v_sc > 0.0f) && (v_pos <= lo_lvl * v_sc));
    bool at_hi = (v_bar >= hi_lvl) || ((v_sc > 0.0f) && (v_pos >= hi_lvl * v_sc));
    if (valid && at_lo) {
        prob_left = 1.0f;
    }
    if (at_hi) {
        prob_left = 0.0f;
    }
    return (u_rand < prob_left) ? lo : hi;
}

inline float muon_m_prev_decode(uint ms_prev_u, int mq_prev_i, bool use_shift24) {
    if (ms_prev_u == 255u) {
        return NAN;
    }
    if (use_shift24) {
        return float(mq_prev_i) * exp2(float(int(ms_prev_u) - 127 + 24));
    }
    if (ms_prev_u == 0u) {
        return (float(mq_prev_i) * F32_MIN_NORMAL) * 0.5f;
    }
    return float(mq_prev_i) * exp2(float(int(ms_prev_u) - 127));
}

inline char muon_quant_i8_elem(
    float m_new_eff,
    uint m_bits,
    uint abs_bits,
    int exp_i,
    float s_safe,
    bool use_shift24,
    bool is_nonfinite
) {
    if (is_nonfinite) {
        return char(0);
    }
    float raw_scaled = 0.0f;
    if (exp_i == 0) {
        if ((!use_shift24) && (abs_bits > 0u) && (abs_bits < 0x00800000u)) {
            float sign = ((m_bits & 0x80000000u) != 0u) ? -1.0f : 1.0f;
            raw_scaled = sign * float(abs_bits) * exp2(-22.0f);
        } else {
            raw_scaled = use_shift24 ? (m_new_eff * exp2(103.0f)) : (m_new_eff * F32_POW2_127);
        }
    } else {
        raw_scaled = m_new_eff / s_safe;
    }
    float scaled = clamp(raw_scaled, -127.0f, 127.0f);
    float rounded = clamp(ties_to_even_rint(scaled), -127.0f, 127.0f);
    return char(int(rounded));
}

inline float4 load_grad_vec4_f32(device const float* g_in, uint vec_idx) {
    return reinterpret_cast<device const float4*>(g_in)[vec_idx];
}

inline float4 load_grad_vec4_f32(device const ushort* g_in, uint vec_idx) {
    ushort4 gv = reinterpret_cast<device const ushort4*>(g_in)[vec_idx];
    return float4(
        bf16_u16_to_fp32(gv.x),
        bf16_u16_to_fp32(gv.y),
        bf16_u16_to_fp32(gv.z),
        bf16_u16_to_fp32(gv.w)
    );
}

// Kernel 1: Exact Philox-4x32-7 FP32 -> BF16 stochastic rounding.
kernel void zipsr_philox4x32_7_bf16_sr_kernel(
    device const float* x_in   [[buffer(0)]],
    device ushort* out_bf16    [[buffer(1)]],
    constant uint& numel       [[buffer(2)]],
    constant uint& seed_lo     [[buffer(3)]],
    constant uint& seed_hi     [[buffer(4)]],
    constant uint& step_lo     [[buffer(5)]],
    constant uint& step_hi     [[buffer(6)]],
    constant uint& n_rounds    [[buffer(7)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid >= numel) {
        return;
    }
    uint4 r = philox4x32_7(seed_lo, seed_hi, gid, 0u, step_lo, step_hi, n_rounds);
    out_bf16[gid] = fp32_to_bf16_sr_u16(x_in[gid], r.x & 0xFFFFu);
}

// Kernel 2: Block-128 row-wise symmetric INT8-RTN (ties-to-even) + UE8M0 scale (64t x 2e).
// Two SIMD-32 groups per 128-element block cut shared memory 1024 B -> 16 B and barriers 15 -> 2.
// @formal:metal_kernel tg_threads=64 shared_array=s_flags_u shared_slots=2 require_device_fence=true
template <typename GradT>
kernel void zipsr_muon_int8_ue8m0_kernel(
    device const GradT* g_in    [[buffer(0)]],
    device const char* mq_in    [[buffer(1)]],
    device const uchar* ms_in   [[buffer(2)]],
    device char* mq_out         [[buffer(3)]],
    device uchar* ms_out        [[buffer(4)]],
    device ushort* upd_bf16_out [[buffer(5)]],
    constant uint& rows         [[buffer(6)]],
    constant uint& cols         [[buffer(7)]],
    constant uint& n_blk        [[buffer(8)]],
    constant float& beta        [[buffer(9)]],
    constant float& one_m_beta  [[buffer(10)]],
    constant uint& is_first     [[buffer(11)]],
    constant uint& nesterov     [[buffer(12)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint r = tgid.y;
    uint bc = tgid.x;
    if (r >= rows || bc >= n_blk) {
        return;
    }
    uint sg_id = tid >> 5u;
    uint lane = tid & 31u;
    uint c0 = bc * 128u + tid * 2u;
    uint c1 = c0 + 1u;
    bool valid0 = (c0 < cols);
    bool valid1 = (c1 < cols);
    uint idx0 = r * cols + c0;
    uint idx1 = idx0 + 1u;
    uint s_idx = r * n_blk + bc;

    uint g_bits0 = valid0 ? load_grad_f32_bits(g_in[idx0]) : 0u;
    uint g_bits1 = valid1 ? load_grad_f32_bits(g_in[idx1]) : 0u;
    uint g_abs0 = g_bits0 & 0x7FFFFFFFu;
    uint g_abs1 = g_bits1 & 0x7FFFFFFFu;
    float g_val0 = valid0 ? as_type<float>(g_bits0) : 0.0f;
    float g_val1 = valid1 ? as_type<float>(g_bits1) : 0.0f;
    uint ms_prev_u = (is_first == 0u) ? uint(ms_in[s_idx]) : 127u;
    int mq_prev0 = ((is_first == 0u) && valid0) ? int(mq_in[idx0]) : 0;
    int mq_prev1 = ((is_first == 0u) && valid1) ? int(mq_in[idx1]) : 0;

    bool direct_g = (is_first != 0u) && (beta == 0.0f);
    bool t_near_sub = (!direct_g) && (
        (valid0 && (((g_abs0 > 0u) && (g_abs0 < 0x0D800000u)) || ((is_first == 0u) && (ms_prev_u < 27u)))) ||
        (valid1 && (((g_abs1 > 0u) && (g_abs1 < 0x0D800000u)) || ((is_first == 0u) && (ms_prev_u < 27u))))
    );
    bool t_large = (!direct_g) && (
        (valid0 && ((g_abs0 >= 0x71800000u) || ((is_first == 0u) && (ms_prev_u >= 227u)))) ||
        (valid1 && ((g_abs1 >= 0x71800000u) || ((is_first == 0u) && (ms_prev_u >= 227u))))
    );
    uint local_flags = (t_near_sub ? 1u : 0u) | (t_large ? 2u : 0u);
    uint sg_flags = simd_or(local_flags);
    threadgroup uint s_flags_u[2];
    if (lane == 0u) {
        s_flags_u[sg_id] = sg_flags;  // @formal:tg_write array=s_flags_u
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint blk_flags = s_flags_u[0] | s_flags_u[1];  // @formal:tg_read_cross_lane array=s_flags_u
    bool use_shift24 = ((blk_flags & 1u) != 0u) && ((blk_flags & 2u) == 0u);

    float m_prev0 = (is_first == 0u && valid0) ? muon_m_prev_decode(ms_prev_u, mq_prev0, use_shift24) : 0.0f;
    float m_prev1 = (is_first == 0u && valid1) ? muon_m_prev_decode(ms_prev_u, mq_prev1, use_shift24) : 0.0f;
    float g_eff0 = (use_shift24 && valid0) ? f32_from_bits_scaled24(g_bits0) : g_val0;
    float g_eff1 = (use_shift24 && valid1) ? f32_from_bits_scaled24(g_bits1) : g_val1;
    float m_new0 = direct_g ? g_val0 : (beta * m_prev0 + one_m_beta * g_eff0);
    float m_new1 = direct_g ? g_val1 : (beta * m_prev1 + one_m_beta * g_eff1);
    uint m_bits0 = direct_g ? g_bits0 : as_type<uint>(m_new0);
    uint m_bits1 = direct_g ? g_bits1 : as_type<uint>(m_new1);
    uint abs0 = m_bits0 & 0x7FFFFFFFu;
    uint abs1 = m_bits1 & 0x7FFFFFFFu;

    uint local_abs = max(valid0 ? abs0 : 0u, valid1 ? abs1 : 0u);
    uint sg_abs = simd_max(local_abs);
    threadgroup uint s_abs_u[2];
    if (lane == 0u) {
        s_abs_u[sg_id] = sg_abs;  // @formal:tg_write array=s_abs_u
    }
    // Single barrier guards both s_abs_u cross-lane read and aliased ms_in/mq_in reads.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint amax_bits = max(s_abs_u[0], s_abs_u[1]);  // @formal:tg_read_cross_lane array=s_abs_u

    bool is_nonfinite = (amax_bits >= 0x7F800000u);
    bool is_zero = (amax_bits == 0u);
    bool is_sub = (!is_zero) && (!is_nonfinite) && (!use_shift24) && (amax_bits < 0x00800000u);

    int exp_i = 127;
    float s_safe = 1.0f;
    if (is_nonfinite) {
        exp_i = 255;
    } else if (!is_zero && is_sub) {
        exp_i = 0;
    } else if (!is_zero) {
        float amax = as_type<float>(amax_bits);
        float thresh = use_shift24 ? (MUON_NORMAL_AMAX_THRESH * 16777216.0f) : MUON_NORMAL_AMAX_THRESH;
        if (amax <= thresh) {
            exp_i = 0;
        } else {
            float bias = use_shift24 ? 95.0f : 119.0f;
            exp_i = int(clamp(ceil(log2(amax * (256.0f / 127.0f))) + bias, 0.0f, 254.0f));
            int eff_exp = use_shift24 ? (exp_i - 127 + 24) : (exp_i - 127);
            s_safe = exp2(float(eff_exp));
        }
    }

    if (tid == 0u) {
        ms_out[s_idx] = uchar(exp_i & 0xFF);
    }
    if (valid0) {
        float m_u0 = use_shift24 ? (m_new0 * exp2(-24.0f)) : m_new0;
        float upd0 = (nesterov != 0u) ? (one_m_beta * g_val0 + beta * m_u0) : m_u0;
        mq_out[idx0] = muon_quant_i8_elem(m_new0, m_bits0, abs0, exp_i, s_safe, use_shift24, is_nonfinite);
        upd_bf16_out[idx0] = fp32_to_bf16_rtn_u16(upd0);
    }
    if (valid1) {
        float m_u1 = use_shift24 ? (m_new1 * exp2(-24.0f)) : m_new1;
        float upd1 = (nesterov != 0u) ? (one_m_beta * g_val1 + beta * m_u1) : m_u1;
        mq_out[idx1] = muon_quant_i8_elem(m_new1, m_bits1, abs1, exp_i, s_safe, use_shift24, is_nonfinite);
        upd_bf16_out[idx1] = fp32_to_bf16_rtn_u16(upd1);
    }
}

template [[host_name("zipsr_muon_int8_ue8m0_f32g")]]
kernel void zipsr_muon_int8_ue8m0_kernel<float>(
    device const float*, device const char*, device const uchar*, device char*,
    device uchar*, device ushort*, constant uint&, constant uint&, constant uint&,
    constant float&, constant float&, constant uint&, constant uint&, uint2, uint);
template [[host_name("zipsr_muon_int8_ue8m0_bf16g")]]
kernel void zipsr_muon_int8_ue8m0_kernel<ushort>(
    device const ushort*, device const char*, device const uchar*, device char*,
    device uchar*, device ushort*, constant uint&, constant uint&, constant uint&,
    constant float&, constant float&, constant uint&, constant uint&, uint2, uint);

// Kernel 3: Block-128 NF4 + Dyn4 division-free ZipSR-AdamW BF16-SR step (64t x 2 elems).
// One threadgroup of 64 threads (2 SIMD-32 groups) handles one 128-element block (64 pairs).
// Packed ABI uses 14/31 buffer slots (leaving 17 free slots for future extensions).
// Separate read-only input slots (0..5) and output slots (6..10) allow safe aliasing
// (in == out via is_donatable() + copy_shared_buffer) AND safe non-donated fallback.
// Enforces [BC-U3-MLX-COLD]: separate s_red_phi[2] and s_cold_u[2] (zero float bitwise OR,
// zero extra barriers on the hot path).
template <typename GradT>
kernel void zipsr_adamw_nf4_dyn4_step_kernel(
    device const ushort* p_in          [[buffer(0)]],
    device const GradT* g_in           [[buffer(1)]],
    device const uchar* mq_in          [[buffer(2)]],
    device const float* ms_in          [[buffer(3)]],
    device const uchar* vq_in          [[buffer(4)]],
    device const float* vs_in          [[buffer(5)]],
    device ushort* p_out               [[buffer(6)]],
    device uchar* mq_out               [[buffer(7)]],
    device float* ms_out               [[buffer(8)]],
    device uchar* vq_out               [[buffer(9)]],
    device float* vs_out               [[buffer(10)]],
    device const uint* dims_seed_flags [[buffer(11)]],
    device const float* fparams        [[buffer(12)]],
    device const uint* step_u          [[buffer(13)]],
    uint blk_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint numel = dims_seed_flags[0];
    uint seed_lo = dims_seed_flags[1];
    uint seed_hi = dims_seed_flags[2];
    uint use_cautious = dims_seed_flags[3];
    uint m_nf4_sr = dims_seed_flags[4];
    uint n_rounds = dims_seed_flags[5];

    // fparams layout: [0]=lr, [1]=beta1, [2]=beta2, [3]=eps, [4]=weight_decay,
    // [5]=inv_bc1, [6]=inv_sqrt_bc2, [7]=one_m_beta1, [8]=one_m_beta2,
    // [9]=lr_wd_host, [10]=cautious_min_phi.
    float lr = fparams[0];
    float beta1 = fparams[1];
    float beta2 = fparams[2];
    float eps = fparams[3];
    float inv_bc1 = fparams[5];
    float inv_sqrt_bc2 = fparams[6];
    float one_m_beta1 = fparams[7];
    float one_m_beta2 = fparams[8];
    float lr_wd_host = fparams[9];
    float cautious_min_phi = fparams[10];

    uint step_lo = step_u[0];
    uint step_hi = step_u[1];
    uint is_first = step_u[2];

    threadgroup float s_red[4];
    threadgroup float s_red_phi[2];
    threadgroup uint s_cold_u[2];

    // Threadgroup-uniform guard (numel % 128 == 0 guarantees all 64 pairs are valid).
    if (blk_id * 128u >= numel) {
        return;
    }
    uint sg_id = tid >> 5u;
    uint lane = tid & 31u;
    uint pair_idx = blk_id * 64u + tid;
    uint idx0 = blk_id * 128u + tid * 2u;
    uint idx1 = idx0 + 1u;

    // Scalar paired loads (immune to non-4/8B-aligned sliced array offsets; race-free if in == out).
    ushort p0_u = p_in[idx0];
    ushort p1_u = p_in[idx1];
    float g0 = load_grad_f32(g_in[idx0]);
    float g1 = load_grad_f32(g_in[idx1]);
    float ms_prev = (is_first == 0u) ? ms_in[blk_id] : 0.0f;
    float vs_prev = (is_first == 0u) ? vs_in[blk_id] : 0.0f;

    bool nz_g = ((as_type<uint>(g0) & 0x7FFFFFFFu) != 0u) ||
                ((as_type<uint>(g1) & 0x7FFFFFFFu) != 0u);
    bool p_special = ((p0_u & 0x7F80u) == 0x7F80u) || ((p1_u & 0x7F80u) == 0x7F80u) ||
                     (p0_u == 0x8000u) || (p1_u == 0x8000u);
    bool state_zero = (is_first == 1u) || ((ms_prev == 0.0f) && (vs_prev == 0.0f));
    bool cold_lane = (lr_wd_host == 0.0f) && !nz_g && !p_special && state_zero;

    float m_prev0 = 0.0f;
    float m_prev1 = 0.0f;
    float v_prev0 = 0.0f;
    float v_prev1 = 0.0f;
    if (is_first == 0u) {
        uint mp = uint(mq_in[pair_idx]);
        uint vp = uint(vq_in[pair_idx]);
        m_prev0 = NF4_LEVELS[mp & 0xFu] * ms_prev;
        m_prev1 = NF4_LEVELS[(mp >> 4u) & 0xFu] * ms_prev;
        v_prev0 = DYN4_LEVELS[vp & 0xFu] * vs_prev;
        v_prev1 = DYN4_LEVELS[(vp >> 4u) & 0xFu] * vs_prev;
    }

    float m0 = beta1 * m_prev0 + one_m_beta1 * g0;
    float m1 = beta1 * m_prev1 + one_m_beta1 * g1;
    float v_raw0 = beta2 * v_prev0 + one_m_beta2 * (g0 * g0);
    float v_raw1 = beta2 * v_prev1 + one_m_beta2 * (g1 * g1);
    float v_pos0 = (v_raw0 != v_raw0) ? NAN : max(v_raw0, 0.0f);
    float v_pos1 = (v_raw1 != v_raw1) ? NAN : max(v_raw1, 0.0f);
    float sqrt_v0 = sqrt(v_pos0) * inv_sqrt_bc2;
    float sqrt_v1 = sqrt(v_pos1) * inv_sqrt_bc2;
    float inv_den0 = 1.0f / (sqrt_v0 + eps);
    float inv_den1 = 1.0f / (sqrt_v1 + eps);
    float upd0 = (m0 * inv_bc1) * inv_den0;
    float upd1 = (m1 * inv_bc1) * inv_den1;

    // Barrier 1 ([BC-U3-MLX-COLD]): separate s_red_phi[2] + s_cold_u[2], zero extra hot barrier.
    bool aligned0 = (m0 * g0) > 0.0f;
    bool aligned1 = (m1 * g1) > 0.0f;
    if ((use_cautious != 0u) || (lr_wd_host == 0.0f)) {
        uint sg_cnt = simd_sum(uint(aligned0) + uint(aligned1));
        float sg_phi = float(sg_cnt);
        bool sg_cold = simd_all(cold_lane);
        if (lane == 0u) {
            s_red_phi[sg_id] = sg_phi;            // @formal:k3_b1_write
            s_cold_u[sg_id] = sg_cold ? 1u : 0u;  // @formal:k3_b1_write
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);  // @formal:k3_barrier1
        float phi_sum = s_red_phi[0] + s_red_phi[1];  // @formal:k3_b1_read
        uint cold_all = s_cold_u[0] & s_cold_u[1];    // @formal:k3_b1_read
        if ((lr_wd_host == 0.0f) && (cold_all != 0u)) {
            // 0-bit exact cold block (wd == 0, all zero grad, zero prior state, finite weight).
            p_out[idx0] = p0_u;
            p_out[idx1] = p1_u;
            mq_out[pair_idx] = uchar(0x77u);
            vq_out[pair_idx] = uchar(0x00u);
            if (tid == 0u) {
                ms_out[blk_id] = GUARDED_ABSMAX_EPS;
                vs_out[blk_id] = GUARDED_ABSMAX_EPS;
            }
            return;
        }
        if (use_cautious != 0u) {
            float phi = max(phi_sum * (1.0f / 128.0f), cautious_min_phi);
            upd0 = aligned0 ? (upd0 / phi) : 0.0f;
            upd1 = aligned1 ? (upd1 / phi) : 0.0f;
        }
    }

    // Barrier 2: NaN-guarded simd_max for amax(m) / amax(v) + mem_device aliasing fence.
    float lm = ((m0 != m0) || (m1 != m1)) ? NAN : max(fabs(m0), fabs(m1));
    float lv = ((v_pos0 != v_pos0) || (v_pos1 != v_pos1)) ? NAN : max(v_pos0, v_pos1);
    float sg_m = simd_any(lm != lm) ? NAN : simd_max(lm);
    float sg_v = simd_any(lv != lv) ? NAN : simd_max(lv);
    if (lane == 0u) {
        s_red[sg_id] = sg_m;            // @formal:k3_b2_write
        s_red[sg_id + 2u] = sg_v;       // @formal:k3_b2_write
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);  // @formal:k3_barrier2

    float m_sc_new = 0.0f;
    float v_sc_new = 0.0f;
    float inv_m_sc = 0.0f;
    float inv_v_sc = 0.0f;
    float scale_sqrt_bc2 = 0.0f;
    float inv_scale_sqrt_bc2 = 0.0f;
    if (lane == 0u) {
        float bm0 = s_red[0];  // @formal:k3_b2_read
        float bm1 = s_red[1];  // @formal:k3_b2_read
        float bv0 = s_red[2];  // @formal:k3_b2_read
        float bv1 = s_red[3];  // @formal:k3_b2_read
        float blk_m = ((bm0 != bm0) || (bm1 != bm1)) ? NAN : max(bm0, bm1);
        float blk_v = ((bv0 != bv0) || (bv1 != bv1)) ? NAN : max(bv0, bv1);
        m_sc_new = (blk_m != blk_m) ? NAN : clamp(blk_m, GUARDED_ABSMAX_EPS, FP32_MAX_VAL);
        v_sc_new = (blk_v != blk_v) ? NAN : clamp(blk_v, GUARDED_ABSMAX_EPS, FP32_MAX_VAL);
        inv_m_sc = 1.0f / m_sc_new;
        inv_v_sc = 1.0f / v_sc_new;
        scale_sqrt_bc2 = sqrt(v_sc_new) * inv_sqrt_bc2;
        inv_scale_sqrt_bc2 = 1.0f / max(scale_sqrt_bc2, 1e-30f);
    }
    m_sc_new = simd_broadcast_first(m_sc_new);
    v_sc_new = simd_broadcast_first(v_sc_new);
    inv_m_sc = simd_broadcast_first(inv_m_sc);
    inv_v_sc = simd_broadcast_first(inv_v_sc);
    scale_sqrt_bc2 = simd_broadcast_first(scale_sqrt_bc2);
    inv_scale_sqrt_bc2 = simd_broadcast_first(inv_scale_sqrt_bc2);

    // Single Philox-4x32-7 call per pair (ALU halved, 0-bit identical).
    uint4 r = philox4x32_7(seed_lo, seed_hi, pair_idx, 0u, step_lo, step_hi, n_rounds);
    float w0 = bf16_u16_to_fp32(p0_u);
    float w1 = bf16_u16_to_fp32(p1_u);
    float w0_dec = w0 - lr_wd_host * w0;
    float w1_dec = w1 - lr_wd_host * w1;
    float w0_ideal = (lr != 0.0f) ? (w0_dec - lr * upd0) : w0_dec;
    float w1_ideal = (lr != 0.0f) ? (w1_dec - lr * upd1) : w1_dec;

    uint qm0 = 0u;
    uint qm1 = 0u;
    if (m_nf4_sr != 0u) {
        qm0 = quantize_nf4_sr_code(m0, inv_m_sc, float(r.w & 0xFFFFu) * 1.52587890625e-05f);
        qm1 = quantize_nf4_sr_code(m1, inv_m_sc, float((r.w >> 16u) & 0xFFFFu) * 1.52587890625e-05f);
    } else {
        qm0 = quantize_nf4_rtn_code(m0, inv_m_sc);
        qm1 = quantize_nf4_rtn_code(m1, inv_m_sc);
    }
    float uv0 = float((r.y >> 8u) & 0xFFFFFFu) * 5.960464477539063e-08f;
    float uv1 = float((r.z >> 8u) & 0xFFFFFFu) * 5.960464477539063e-08f;
    uint qv0 = dyn4_sr_quant_nodiv(
        v_pos0, sqrt_v0, inv_den0, v_sc_new, inv_v_sc,
        scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, uv0
    );
    uint qv1 = dyn4_sr_quant_nodiv(
        v_pos1, sqrt_v1, inv_den1, v_sc_new, inv_v_sc,
        scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, uv1
    );

    p_out[idx0] = fp32_to_bf16_sr_u16(w0_ideal, r.x & 0xFFFFu);
    p_out[idx1] = fp32_to_bf16_sr_u16(w1_ideal, (r.x >> 16u) & 0xFFFFu);
    mq_out[pair_idx] = uchar((qm0 & 0xFu) | ((qm1 & 0xFu) << 4u));
    vq_out[pair_idx] = uchar((qv0 & 0xFu) | ((qv1 & 0xFu) << 4u));
    if (tid == 0u) {
        ms_out[blk_id] = m_sc_new;
        vs_out[blk_id] = v_sc_new;
    }
}

template [[host_name("zipsr_adamw_nf4_dyn4_step_f32g")]]
kernel void zipsr_adamw_nf4_dyn4_step_kernel<float>(
    device const ushort*, device const float*, device const uchar*, device const float*,
    device const uchar*, device const float*, device ushort*, device uchar*, device float*,
    device uchar*, device float*, device const uint*, device const float*, device const uint*, uint, uint);
template [[host_name("zipsr_adamw_nf4_dyn4_step_bf16g")]]
kernel void zipsr_adamw_nf4_dyn4_step_kernel<ushort>(
    device const ushort*, device const ushort*, device const uchar*, device const float*,
    device const uchar*, device const float*, device ushort*, device uchar*, device float*,
    device uchar*, device float*, device const uint*, device const float*, device const uint*, uint, uint);

// Kernel 4: Fused Muon BF16-SR writeback with strict SG-1 CWD sign predicate.
// 12 static buffer slots / 6 MLX slots (<= 31). Per-element Philox-4x32-7 counter
// matches zipsr-adamw `_muon_bf16_sr_writeback_kernel` 0-bit across CUDA/ROCm/Metal.
template <typename OrthoT>
kernel void zipsr_muon_bf16_sr_writeback_kernel(
    device const ushort* p_in   [[buffer(0)]],
    device const OrthoT* o_in   [[buffer(1)]],
    device ushort* p_out        [[buffer(2)]],
    constant uint& numel        [[buffer(3)]],
    constant float& decay       [[buffer(4)]],
    constant float& eff_lr      [[buffer(5)]],
    constant uint& seed_lo      [[buffer(6)]],
    constant uint& seed_hi      [[buffer(7)]],
    constant uint& step_lo      [[buffer(8)]],
    constant uint& step_hi      [[buffer(9)]],
    constant uint& use_cwd      [[buffer(10)]],
    constant uint& n_rounds     [[buffer(11)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= numel) {
        return;
    }
    float p_f32 = bf16_u16_to_fp32(p_in[gid]);
    float o_f32 = load_grad_f32(o_in[gid]);
    // IEEE-754 SG-1: strict > 0.0f (no fast-math sign folding; +0.0/-0.0 do not decay).
    float eff_decay = ((use_cwd != 0u) && !((p_f32 * o_f32) > 0.0f)) ? 1.0f : decay;
    float upd = (eff_lr == 0.0f) ? 0.0f : (eff_lr * o_f32);
    float w_ideal = p_f32 * eff_decay - upd;
    uint4 r = philox4x32_7(seed_lo, seed_hi, gid, 0u, step_lo, step_hi, n_rounds);
    p_out[gid] = fp32_to_bf16_sr_u16(w_ideal, r.x & 0xFFFFu);
}

template [[host_name("zipsr_muon_bf16_sr_wb_f32o")]]
kernel void zipsr_muon_bf16_sr_writeback_kernel<float>(
    device const ushort*, device const float*, device ushort*, constant uint&, constant float&,
    constant float&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint);
template [[host_name("zipsr_muon_bf16_sr_wb_bf16o")]]
kernel void zipsr_muon_bf16_sr_writeback_kernel<ushort>(
    device const ushort*, device const ushort*, device ushort*, constant uint&, constant float&,
    constant float&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint);

// Kernel 3v: Fixed-TG=32 vec4, constant-cached LUTs/params, unrolled Philox-4x32-7,
// hoisted m_nf4_sr branch, FP_CONTRACT OFF, and 0-bit SHA-256 parity.
template <typename GradT>
[[max_total_threads_per_threadgroup(32)]]
kernel void zipsr_adamw_nf4_dyn4_step_vec4_kernel(
    device const ushort* p_in            [[buffer(0)]],
    device const GradT* g_in             [[buffer(1)]],
    device const uchar* mq_in            [[buffer(2)]],
    device const float* ms_in            [[buffer(3)]],
    device const uchar* vq_in            [[buffer(4)]],
    device const float* vs_in            [[buffer(5)]],
    device ushort* p_out                 [[buffer(6)]],
    device uchar* mq_out                 [[buffer(7)]],
    device float* ms_out                 [[buffer(8)]],
    device uchar* vq_out                 [[buffer(9)]],
    device float* vs_out                 [[buffer(10)]],
    constant uint* dims_seed_flags       [[buffer(11)]],
    constant float* fparams              [[buffer(12)]],
    constant uint* step_u                [[buffer(13)]],
    uint blk_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]]
) {
    uint numel = dims_seed_flags[0];
    if (blk_id * 128u >= numel) {
        return;
    }
    uint seed_lo = dims_seed_flags[1], seed_hi = dims_seed_flags[2];
    uint use_cautious = dims_seed_flags[3], m_nf4_sr = dims_seed_flags[4], n_rounds = dims_seed_flags[5];
    float lr = fparams[0], beta1 = fparams[1], beta2 = fparams[2], eps = fparams[3];
    float inv_bc1 = fparams[5], inv_sqrt_bc2 = fparams[6];
    float one_m_beta1 = fparams[7], one_m_beta2 = fparams[8];
    float lr_wd_host = fparams[9], cautious_min_phi = fparams[10];
    uint step_lo = step_u[0], step_hi = step_u[1], is_first = step_u[2];

    uint vec_idx = blk_id * 32u + tid;
    uint pair0 = blk_id * 64u + tid * 2u;
    uint pair1 = pair0 + 1u;
    ushort4 pv = reinterpret_cast<device const ushort4*>(p_in)[vec_idx];
    float4 gv = load_grad_vec4_f32(g_in, vec_idx);
    float ms_prev = (is_first == 0u) ? ms_in[blk_id] : 0.0f;
    float vs_prev = (is_first == 0u) ? vs_in[blk_id] : 0.0f;

    bool nz_g = ((as_type<uint>(gv.x) & 0x7FFFFFFFu) != 0u) || ((as_type<uint>(gv.y) & 0x7FFFFFFFu) != 0u) ||
                ((as_type<uint>(gv.z) & 0x7FFFFFFFu) != 0u) || ((as_type<uint>(gv.w) & 0x7FFFFFFFu) != 0u);
    bool p_special = ((pv.x & 0x7F80u) == 0x7F80u) || ((pv.y & 0x7F80u) == 0x7F80u) ||
                     ((pv.z & 0x7F80u) == 0x7F80u) || ((pv.w & 0x7F80u) == 0x7F80u) ||
                     (pv.x == 0x8000u) || (pv.y == 0x8000u) || (pv.z == 0x8000u) || (pv.w == 0x8000u);
    bool cold_lane = (lr_wd_host == 0.0f) && !nz_g && !p_special && ((is_first == 1u) || ((ms_prev == 0.0f) && (vs_prev == 0.0f)));

    float4 mp = float4(0.0f), vp = float4(0.0f);
    if (is_first == 0u) {
        uint mp0 = uint(mq_in[pair0]), mp1 = uint(mq_in[pair1]);
        uint vp0 = uint(vq_in[pair0]), vp1 = uint(vq_in[pair1]);
        mp = float4(
            NF4_LEVELS[mp0 & 0xFu] * ms_prev,
            NF4_LEVELS[(mp0 >> 4u) & 0xFu] * ms_prev,
            NF4_LEVELS[mp1 & 0xFu] * ms_prev,
            NF4_LEVELS[(mp1 >> 4u) & 0xFu] * ms_prev
        );
        vp = float4(
            DYN4_LEVELS[vp0 & 0xFu] * vs_prev,
            DYN4_LEVELS[(vp0 >> 4u) & 0xFu] * vs_prev,
            DYN4_LEVELS[vp1 & 0xFu] * vs_prev,
            DYN4_LEVELS[(vp1 >> 4u) & 0xFu] * vs_prev
        );
    }

    float4 m = beta1 * mp + one_m_beta1 * gv;
    float4 v_raw = beta2 * vp + one_m_beta2 * (gv * gv);
    float4 v_pos = float4(
        (v_raw.x != v_raw.x) ? NAN : max(v_raw.x, 0.0f), (v_raw.y != v_raw.y) ? NAN : max(v_raw.y, 0.0f),
        (v_raw.z != v_raw.z) ? NAN : max(v_raw.z, 0.0f), (v_raw.w != v_raw.w) ? NAN : max(v_raw.w, 0.0f));
    float4 sqrt_v = sqrt(v_pos) * inv_sqrt_bc2;
    float4 inv_den = float4(1.0f) / (sqrt_v + eps);
    float4 upd = (m * inv_bc1) * inv_den;

    bool a0 = (m.x * gv.x) > 0.0f, a1 = (m.y * gv.y) > 0.0f, a2 = (m.z * gv.z) > 0.0f, a3 = (m.w * gv.w) > 0.0f;
    uint sg_cnt = simd_sum(uint(a0) + uint(a1) + uint(a2) + uint(a3));
    bool cold_all = simd_all(cold_lane);
    simdgroup_barrier(mem_flags::mem_device);
    if ((lr_wd_host == 0.0f) && cold_all) {
        reinterpret_cast<device ushort4*>(p_out)[vec_idx] = pv;
        mq_out[pair0] = uchar(0x77u);
        mq_out[pair1] = uchar(0x77u);
        vq_out[pair0] = uchar(0x00u);
        vq_out[pair1] = uchar(0x00u);
        if (tid == 0u) {
            ms_out[blk_id] = GUARDED_ABSMAX_EPS;
            vs_out[blk_id] = GUARDED_ABSMAX_EPS;
        }
        return;
    }
    if (use_cautious != 0u) {
        float phi = max(float(sg_cnt) * (1.0f / 128.0f), cautious_min_phi);
        upd.x = a0 ? (upd.x / phi) : 0.0f; upd.y = a1 ? (upd.y / phi) : 0.0f;
        upd.z = a2 ? (upd.z / phi) : 0.0f; upd.w = a3 ? (upd.w / phi) : 0.0f;
    }

    float lm = ((m.x != m.x) || (m.y != m.y) || (m.z != m.z) || (m.w != m.w)) ? NAN
               : max(max(fabs(m.x), fabs(m.y)), max(fabs(m.z), fabs(m.w)));
    float lv = ((v_pos.x != v_pos.x) || (v_pos.y != v_pos.y) || (v_pos.z != v_pos.z) || (v_pos.w != v_pos.w)) ? NAN
               : max(max(v_pos.x, v_pos.y), max(v_pos.z, v_pos.w));
    float blk_m = simd_any(lm != lm) ? NAN : simd_max(lm);
    float blk_v = simd_any(lv != lv) ? NAN : simd_max(lv);
    float m_sc_new = (blk_m != blk_m) ? NAN : clamp(blk_m, GUARDED_ABSMAX_EPS, FP32_MAX_VAL);
    float v_sc_new = (blk_v != blk_v) ? NAN : clamp(blk_v, GUARDED_ABSMAX_EPS, FP32_MAX_VAL);
    float inv_m_sc = 1.0f / m_sc_new;
    float inv_v_sc = 1.0f / v_sc_new;
    float scale_sqrt_bc2 = sqrt(v_sc_new) * inv_sqrt_bc2;
    float inv_scale_sqrt_bc2 = 1.0f / max(scale_sqrt_bc2, 1e-30f);

    uint4 r0 = (n_rounds == 7u)
        ? philox4x32_7_unrolled(seed_lo, seed_hi, pair0, 0u, step_lo, step_hi)
        : philox4x32_7(seed_lo, seed_hi, pair0, 0u, step_lo, step_hi, n_rounds);
    uint4 r1 = (n_rounds == 7u)
        ? philox4x32_7_unrolled(seed_lo, seed_hi, pair1, 0u, step_lo, step_hi)
        : philox4x32_7(seed_lo, seed_hi, pair1, 0u, step_lo, step_hi, n_rounds);
    float4 w = float4(bf16_u16_to_fp32(pv.x), bf16_u16_to_fp32(pv.y), bf16_u16_to_fp32(pv.z), bf16_u16_to_fp32(pv.w));
    float4 w_dec = w - lr_wd_host * w;
    float4 w_ideal = (lr != 0.0f) ? (w_dec - lr * upd) : w_dec;

    uint qm0, qm1, qm2, qm3;
    if (m_nf4_sr == 0u) {
        qm0 = quantize_nf4_rtn_code(m.x, inv_m_sc);
        qm1 = quantize_nf4_rtn_code(m.y, inv_m_sc);
        qm2 = quantize_nf4_rtn_code(m.z, inv_m_sc);
        qm3 = quantize_nf4_rtn_code(m.w, inv_m_sc);
    } else {
        qm0 = quantize_nf4_sr_code(m.x, inv_m_sc, float(r0.w & 0xFFFFu) * 1.52587890625e-05f);
        qm1 = quantize_nf4_sr_code(m.y, inv_m_sc, float((r0.w >> 16u) & 0xFFFFu) * 1.52587890625e-05f);
        qm2 = quantize_nf4_sr_code(m.z, inv_m_sc, float(r1.w & 0xFFFFu) * 1.52587890625e-05f);
        qm3 = quantize_nf4_sr_code(m.w, inv_m_sc, float((r1.w >> 16u) & 0xFFFFu) * 1.52587890625e-05f);
    }
    uint qv0 = dyn4_sr_quant_nodiv(v_pos.x, sqrt_v.x, inv_den.x, v_sc_new, inv_v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, float((r0.y >> 8u) & 0xFFFFFFu) * 5.960464477539063e-08f);
    uint qv1 = dyn4_sr_quant_nodiv(v_pos.y, sqrt_v.y, inv_den.y, v_sc_new, inv_v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, float((r0.z >> 8u) & 0xFFFFFFu) * 5.960464477539063e-08f);
    uint qv2 = dyn4_sr_quant_nodiv(v_pos.z, sqrt_v.z, inv_den.z, v_sc_new, inv_v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, float((r1.y >> 8u) & 0xFFFFFFu) * 5.960464477539063e-08f);
    uint qv3 = dyn4_sr_quant_nodiv(v_pos.w, sqrt_v.w, inv_den.w, v_sc_new, inv_v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, float((r1.z >> 8u) & 0xFFFFFFu) * 5.960464477539063e-08f);

    reinterpret_cast<device ushort4*>(p_out)[vec_idx] = ushort4(
        fp32_to_bf16_sr_u16(w_ideal.x, r0.x & 0xFFFFu),
        fp32_to_bf16_sr_u16(w_ideal.y, (r0.x >> 16u) & 0xFFFFu),
        fp32_to_bf16_sr_u16(w_ideal.z, r1.x & 0xFFFFu),
        fp32_to_bf16_sr_u16(w_ideal.w, (r1.x >> 16u) & 0xFFFFu)
    );
    mq_out[pair0] = uchar((qm0 & 0xFu) | ((qm1 & 0xFu) << 4u));
    mq_out[pair1] = uchar((qm2 & 0xFu) | ((qm3 & 0xFu) << 4u));
    vq_out[pair0] = uchar((qv0 & 0xFu) | ((qv1 & 0xFu) << 4u));
    vq_out[pair1] = uchar((qv2 & 0xFu) | ((qv3 & 0xFu) << 4u));
    if (tid == 0u) {
        ms_out[blk_id] = m_sc_new;
        vs_out[blk_id] = v_sc_new;
    }
}

template [[host_name("zipsr_adamw_nf4_dyn4_step_vec4_f32g")]]
kernel void zipsr_adamw_nf4_dyn4_step_vec4_kernel<float>(
    device const ushort*, device const float*, device const uchar*, device const float*,
    device const uchar*, device const float*, device ushort*, device uchar*, device float*,
    device uchar*, device float*, constant uint*, constant float*, constant uint*, uint, uint);
template [[host_name("zipsr_adamw_nf4_dyn4_step_vec4_bf16g")]]
kernel void zipsr_adamw_nf4_dyn4_step_vec4_kernel<ushort>(
    device const ushort*, device const ushort*, device const uchar*, device const float*,
    device const uchar*, device const float*, device ushort*, device uchar*, device float*,
    device uchar*, device float*, constant uint*, constant float*, constant uint*, uint, uint);

// [FIX-MLX-3]: Packed-buffer entrypoints for C++ MLX Primitives (exact 9/31 and 6/31 ABI).
// Reuses the shared inline device helpers while preserving 13/12-slot kernels for metal_dispatch.py.
template <typename GradT>
kernel void zipsr_muon_int8_ue8m0_packed_kernel(
    device const GradT* g_in    [[buffer(0)]],
    device const char* mq_in    [[buffer(1)]],
    device const uchar* ms_in   [[buffer(2)]],
    device char* mq_out         [[buffer(3)]],
    device uchar* ms_out        [[buffer(4)]],
    device ushort* upd_bf16_out [[buffer(5)]],
    device const uint* dims     [[buffer(6)]],
    device const float* fparams [[buffer(7)]],
    device const uint* uparams  [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint rows = dims[0];
    uint cols = dims[1];
    uint n_blk = dims[2];
    float beta = fparams[0];
    float one_m_beta = fparams[1];
    uint is_first = uparams[0];
    uint nesterov = uparams[1];
    uint r = tgid.y;
    uint bc = tgid.x;
    if (r >= rows || bc >= n_blk) {
        return;
    }
    uint sg_id = tid >> 5u;
    uint lane = tid & 31u;
    uint c0 = bc * 128u + tid * 2u;
    uint c1 = c0 + 1u;
    bool valid0 = (c0 < cols);
    bool valid1 = (c1 < cols);
    uint idx0 = r * cols + c0;
    uint idx1 = idx0 + 1u;
    uint s_idx = r * n_blk + bc;

    uint g_bits0 = valid0 ? load_grad_f32_bits(g_in[idx0]) : 0u;
    uint g_bits1 = valid1 ? load_grad_f32_bits(g_in[idx1]) : 0u;
    uint g_abs0 = g_bits0 & 0x7FFFFFFFu;
    uint g_abs1 = g_bits1 & 0x7FFFFFFFu;
    float g_val0 = valid0 ? as_type<float>(g_bits0) : 0.0f;
    float g_val1 = valid1 ? as_type<float>(g_bits1) : 0.0f;
    uint ms_prev_u = (is_first == 0u) ? uint(ms_in[s_idx]) : 127u;
    int mq_prev0 = ((is_first == 0u) && valid0) ? int(mq_in[idx0]) : 0;
    int mq_prev1 = ((is_first == 0u) && valid1) ? int(mq_in[idx1]) : 0;

    bool direct_g = (is_first != 0u) && (beta == 0.0f);
    bool t_near_sub = (!direct_g) && (
        (valid0 && (((g_abs0 > 0u) && (g_abs0 < 0x0D800000u)) || ((is_first == 0u) && (ms_prev_u < 27u)))) ||
        (valid1 && (((g_abs1 > 0u) && (g_abs1 < 0x0D800000u)) || ((is_first == 0u) && (ms_prev_u < 27u))))
    );
    bool t_large = (!direct_g) && (
        (valid0 && ((g_abs0 >= 0x71800000u) || ((is_first == 0u) && (ms_prev_u >= 227u)))) ||
        (valid1 && ((g_abs1 >= 0x71800000u) || ((is_first == 0u) && (ms_prev_u >= 227u))))
    );
    uint local_flags = (t_near_sub ? 1u : 0u) | (t_large ? 2u : 0u);
    uint sg_flags = simd_or(local_flags);
    threadgroup uint s_flags_u[2];
    if (lane == 0u) {
        s_flags_u[sg_id] = sg_flags;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint blk_flags = s_flags_u[0] | s_flags_u[1];
    bool use_shift24 = ((blk_flags & 1u) != 0u) && ((blk_flags & 2u) == 0u);

    float m_prev0 = (is_first == 0u && valid0) ? muon_m_prev_decode(ms_prev_u, mq_prev0, use_shift24) : 0.0f;
    float m_prev1 = (is_first == 0u && valid1) ? muon_m_prev_decode(ms_prev_u, mq_prev1, use_shift24) : 0.0f;
    float g_eff0 = (use_shift24 && valid0) ? f32_from_bits_scaled24(g_bits0) : g_val0;
    float g_eff1 = (use_shift24 && valid1) ? f32_from_bits_scaled24(g_bits1) : g_val1;
    float m_new0 = direct_g ? g_val0 : (beta * m_prev0 + one_m_beta * g_eff0);
    float m_new1 = direct_g ? g_val1 : (beta * m_prev1 + one_m_beta * g_eff1);
    uint m_bits0 = direct_g ? g_bits0 : as_type<uint>(m_new0);
    uint m_bits1 = direct_g ? g_bits1 : as_type<uint>(m_new1);
    uint abs0 = m_bits0 & 0x7FFFFFFFu;
    uint abs1 = m_bits1 & 0x7FFFFFFFu;

    uint sg_abs = simd_max(max(valid0 ? abs0 : 0u, valid1 ? abs1 : 0u));
    threadgroup uint s_abs_u[2];
    if (lane == 0u) {
        s_abs_u[sg_id] = sg_abs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint amax_bits = max(s_abs_u[0], s_abs_u[1]);

    bool is_nonfinite = (amax_bits >= 0x7F800000u);
    bool is_zero = (amax_bits == 0u);
    bool is_sub = (!is_zero) && (!is_nonfinite) && (!use_shift24) && (amax_bits < 0x00800000u);
    int exp_i = 127;
    float s_safe = 1.0f;
    if (is_nonfinite) {
        exp_i = 255;
    } else if (!is_zero && is_sub) {
        exp_i = 0;
    } else if (!is_zero) {
        float amax = as_type<float>(amax_bits);
        float thresh = use_shift24 ? (MUON_NORMAL_AMAX_THRESH * 16777216.0f) : MUON_NORMAL_AMAX_THRESH;
        if (amax <= thresh) {
            exp_i = 0;
        } else {
            float bias = use_shift24 ? 95.0f : 119.0f;
            exp_i = int(clamp(ceil(log2(amax * (256.0f / 127.0f))) + bias, 0.0f, 254.0f));
            int eff_exp = use_shift24 ? (exp_i - 127 + 24) : (exp_i - 127);
            s_safe = exp2(float(eff_exp));
        }
    }
    if (tid == 0u) {
        ms_out[s_idx] = uchar(exp_i & 0xFF);
    }
    if (valid0) {
        float m_u0 = use_shift24 ? (m_new0 * exp2(-24.0f)) : m_new0;
        float upd0 = (nesterov != 0u) ? (one_m_beta * g_val0 + beta * m_u0) : m_u0;
        mq_out[idx0] = muon_quant_i8_elem(m_new0, m_bits0, abs0, exp_i, s_safe, use_shift24, is_nonfinite);
        upd_bf16_out[idx0] = fp32_to_bf16_rtn_u16(upd0);
    }
    if (valid1) {
        float m_u1 = use_shift24 ? (m_new1 * exp2(-24.0f)) : m_new1;
        float upd1 = (nesterov != 0u) ? (one_m_beta * g_val1 + beta * m_u1) : m_u1;
        mq_out[idx1] = muon_quant_i8_elem(m_new1, m_bits1, abs1, exp_i, s_safe, use_shift24, is_nonfinite);
        upd_bf16_out[idx1] = fp32_to_bf16_rtn_u16(upd1);
    }
}

template [[host_name("zipsr_muon_int8_ue8m0_packed_f32g")]]
kernel void zipsr_muon_int8_ue8m0_packed_kernel<float>(
    device const float*, device const char*, device const uchar*, device char*,
    device uchar*, device ushort*, device const uint*, device const float*, device const uint*, uint2, uint);
template [[host_name("zipsr_muon_int8_ue8m0_packed_bf16g")]]
kernel void zipsr_muon_int8_ue8m0_packed_kernel<ushort>(
    device const ushort*, device const char*, device const uchar*, device char*,
    device uchar*, device ushort*, device const uint*, device const float*, device const uint*, uint2, uint);

template <typename OrthoT>
kernel void zipsr_muon_bf16_sr_wb_packed_kernel(
    device const ushort* p_in   [[buffer(0)]],
    device const OrthoT* o_in   [[buffer(1)]],
    device ushort* p_out        [[buffer(2)]],
    device const uint* dims     [[buffer(3)]],
    device const float* fparams [[buffer(4)]],
    device const uint* uparams  [[buffer(5)]],
    uint gid                    [[thread_position_in_grid]]
) {
    uint numel = dims[0];
    if (gid >= numel) {
        return;
    }
    float decay = fparams[0];
    float eff_lr = fparams[1];
    uint seed_lo = uparams[0];
    uint seed_hi = uparams[1];
    uint step_lo = uparams[2];
    uint step_hi = uparams[3];
    uint use_cwd = uparams[4];
    uint n_rounds = uparams[5];
    float p_f32 = bf16_u16_to_fp32(p_in[gid]);
    float o_f32 = load_grad_f32(o_in[gid]);
    // IEEE-754 SG-1: strict > 0.0f (no fast-math sign folding; +0.0/-0.0 do not decay).
    float eff_decay = ((use_cwd != 0u) && !((p_f32 * o_f32) > 0.0f)) ? 1.0f : decay;
    float upd = (eff_lr == 0.0f) ? 0.0f : (eff_lr * o_f32);
    float w_ideal = p_f32 * eff_decay - upd;
    uint4 r = philox4x32_7(seed_lo, seed_hi, gid, 0u, step_lo, step_hi, n_rounds);
    p_out[gid] = fp32_to_bf16_sr_u16(w_ideal, r.x & 0xFFFFu);
}

template [[host_name("zipsr_muon_bf16_sr_wb_packed_f32o")]]
kernel void zipsr_muon_bf16_sr_wb_packed_kernel<float>(
    device const ushort*, device const float*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_bf16_sr_wb_packed_bf16o")]]
kernel void zipsr_muon_bf16_sr_wb_packed_kernel<ushort>(
    device const ushort*, device const ushort*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);

// Kernel 5: Mode A dense emb_rowv (row-FP32 v_row + block-128 symmetric INT8 m + BF16-SR).
// Single SIMD-32 (32t x 4e), zero threadgroup arrays, optional ushort4/char4 fast path.
// Single device WAR barrier placed strictly after v_row_in/m_sc_in reads and before all writes.
// @formal:metal_kernel kernel=emb_rowv tg_threads=32 shared_slots=0 require_device_fence=true
template <typename GradT, bool ForceCopyOnCold = false, bool Vec4Fast = false>
[[max_total_threads_per_threadgroup(32)]]
kernel void zipsr_emb_rowv_dense_kernel(
    device const ushort* p_in          [[buffer(0)]],
    device const GradT* g_in           [[buffer(1)]],
    device const float* v_row_in       [[buffer(2)]],
    device const char* m_q_in          [[buffer(3)]],
    device const float* m_sc_in        [[buffer(4)]],
    device const uint* dims_seed_flags [[buffer(5)]],
    device const float* fparams        [[buffer(6)]],
    device const uint* step_u          [[buffer(7)]],
    device ushort* p_out               [[buffer(8)]],
    device float* v_row_out            [[buffer(9)]],
    device char* m_q_out               [[buffer(10)]],
    device float* m_sc_out             [[buffer(11)]],
    uint r                             [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint rows = dims_seed_flags[0];
    if (r >= rows) {
        return;
    }
    uint cols = dims_seed_flags[1];
    uint n_blk = dims_seed_flags[2];
    uint seed_lo = dims_seed_flags[3];
    uint seed_hi = dims_seed_flags[4];
    uint is_first = dims_seed_flags[5];
    uint n_rounds = dims_seed_flags[6];
    uint in_place_donated = ForceCopyOnCold ? 0u : dims_seed_flags[7];

    float lr = fparams[0];
    float beta1 = fparams[1];
    float one_m_beta1 = fparams[2];
    float beta2 = fparams[3];
    float one_m_beta2 = fparams[4];
    float inv_bc1 = fparams[5];
    float inv_sqrt_bc2 = fparams[6];
    float eps = fparams[7];
    float lr_wd = fparams[8];
    float inv_cols = fparams[9];

    uint step_lo = step_u[0];
    uint step_hi = step_u[1];

    ulong row_base = ulong(r) * ulong(cols);
    ulong s_row_base = ulong(r) * ulong(n_blk);

    // Pass 1: row-level sum(g^2) + exact non-zero bitmask guard (zero shared memory).
    float sum_g2_local = 0.0f;
    bool nz_g_lane = false;
    for (uint b = 0u; b < n_blk; ++b) {
        uint c0 = b * 128u + tid * 4u;
        if (Vec4Fast) {
            if (c0 < cols) {
                ulong vec_off = (row_base + ulong(c0)) >> 2ul;
                float4 gv = load_grad_vec4_f32(g_in, vec_off);
                uint4 gb = uint4(as_type<uint>(gv.x), as_type<uint>(gv.y), as_type<uint>(gv.z), as_type<uint>(gv.w));
                sum_g2_local += ((gv.x * gv.x) + (gv.y * gv.y)) + ((gv.z * gv.z) + (gv.w * gv.w));
                nz_g_lane = nz_g_lane || (((gb.x | gb.y | gb.z | gb.w) & 0x7FFFFFFFu) != 0u);
            }
        } else {
            for (uint k = 0u; k < 4u; ++k) {
                uint ck = c0 + k;
                if (ck < cols) {
                    uint gbk = load_grad_f32_bits(g_in[row_base + ulong(ck)]);
                    float gk = as_type<float>(gbk);
                    sum_g2_local += gk * gk;
                    nz_g_lane = nz_g_lane || ((gbk & 0x7FFFFFFFu) != 0u);
                }
            }
        }
    }
    float sum_g2 = simd_sum(sum_g2_local);
    bool row_nz_g = simd_any(nz_g_lane);

    float v_prev = (is_first != 0u) ? 0.0f : v_row_in[r];
    bool is_cold = (!row_nz_g) && (sum_g2 == 0.0f) && (lr_wd == 0.0f) &&
                   (v_prev == 0.0f) && (eps > 0.0f);
    if (is_cold && (is_first == 0u)) {
        bool nz_sc = false;
        for (uint sb = tid; sb < n_blk; sb += 32u) {
            if (m_sc_in[s_row_base + ulong(sb)] != 0.0f) {
                nz_sc = true;
            }
        }
        if (simd_any(nz_sc)) {
            is_cold = false;
        }
    }

    // Mandatory WAR fence: all reads of v_row_in / cold m_sc_in complete before any device write.
    simdgroup_barrier(mem_flags::mem_device);  // @formal:emb_war_device_barrier

    if (is_cold) {
        if (in_place_donated != 0u) {
            if (tid == 0u) {
                v_row_out[r] = 0.0f;
            }
            return;
        }
        for (uint b = 0u; b < n_blk; ++b) {
            uint c0 = b * 128u + tid * 4u;
            if (Vec4Fast) {
                if (c0 < cols) {
                    ulong vec_off = (row_base + ulong(c0)) >> 2ul;
                    reinterpret_cast<device ushort4*>(p_out)[vec_off] =
                        reinterpret_cast<device const ushort4*>(p_in)[vec_off];
                    reinterpret_cast<device char4*>(m_q_out)[vec_off] =
                        reinterpret_cast<device const char4*>(m_q_in)[vec_off];
                }
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    uint ck = c0 + k;
                    if (ck < cols) {
                        ulong idx = row_base + ulong(ck);
                        p_out[idx] = p_in[idx];
                        m_q_out[idx] = m_q_in[idx];
                    }
                }
            }
        }
        for (uint sb = tid; sb < n_blk; sb += 32u) {
            m_sc_out[s_row_base + ulong(sb)] = m_sc_in[s_row_base + ulong(sb)];
        }
        if (tid == 0u) {
            v_row_out[r] = 0.0f;
        }
        return;
    }

    // Pass 2: active row update, dual Philox-4x32-7 counters per lane matching v0.2 oracle 0-bit.
    float v_new = beta2 * v_prev + one_m_beta2 * (sum_g2 * inv_cols);
    if (tid == 0u) {
        v_row_out[r] = v_new;
    }
    float v_pos = (v_new != v_new) ? NAN : max(v_new, 0.0f);
    float inv_den = 1.0f / (sqrt(v_pos) * inv_sqrt_bc2 + eps);
    ulong pairs_per_row = (ulong(cols) + 1ul) >> 1ul;

    for (uint b = 0u; b < n_blk; ++b) {
        uint c0 = b * 128u + tid * 4u;
        float s_prev = (is_first != 0u) ? 0.0f : m_sc_in[s_row_base + ulong(b)];
        float4 g_v = float4(0.0f);
        float4 w_v = float4(0.0f);
        float4 mp_v = float4(0.0f);
        bool v0 = false, v1 = false, v2 = false, v3 = false;
        if (Vec4Fast) {
            if (c0 < cols) {
                v0 = true; v1 = true; v2 = true; v3 = true;
                ulong vec_off = (row_base + ulong(c0)) >> 2ul;
                g_v = load_grad_vec4_f32(g_in, vec_off);
                ushort4 pv = reinterpret_cast<device const ushort4*>(p_in)[vec_off];
                w_v = float4(
                    bf16_u16_to_fp32(pv.x), bf16_u16_to_fp32(pv.y),
                    bf16_u16_to_fp32(pv.z), bf16_u16_to_fp32(pv.w)
                );
                if (is_first == 0u) {
                    char4 mqv = reinterpret_cast<device const char4*>(m_q_in)[vec_off];
                    mp_v = float4(float(mqv.x), float(mqv.y), float(mqv.z), float(mqv.w)) * s_prev;
                }
            }
        } else {
            v0 = (c0 < cols); v1 = (c0 + 1u < cols); v2 = (c0 + 2u < cols); v3 = (c0 + 3u < cols);
            if (v0) {
                ulong i0 = row_base + ulong(c0);
                g_v.x = load_grad_f32(g_in[i0]); w_v.x = bf16_u16_to_fp32(p_in[i0]);
                mp_v.x = (is_first == 0u) ? (float(m_q_in[i0]) * s_prev) : 0.0f;
            }
            if (v1) {
                ulong i1 = row_base + ulong(c0 + 1u);
                g_v.y = load_grad_f32(g_in[i1]); w_v.y = bf16_u16_to_fp32(p_in[i1]);
                mp_v.y = (is_first == 0u) ? (float(m_q_in[i1]) * s_prev) : 0.0f;
            }
            if (v2) {
                ulong i2 = row_base + ulong(c0 + 2u);
                g_v.z = load_grad_f32(g_in[i2]); w_v.z = bf16_u16_to_fp32(p_in[i2]);
                mp_v.z = (is_first == 0u) ? (float(m_q_in[i2]) * s_prev) : 0.0f;
            }
            if (v3) {
                ulong i3 = row_base + ulong(c0 + 3u);
                g_v.w = load_grad_f32(g_in[i3]); w_v.w = bf16_u16_to_fp32(p_in[i3]);
                mp_v.w = (is_first == 0u) ? (float(m_q_in[i3]) * s_prev) : 0.0f;
            }
        }

        float4 m_new = beta1 * mp_v + one_m_beta1 * g_v;
        float4 upd = (m_new * inv_bc1) * inv_den;
        float4 w_dec = w_v - lr_wd * w_v;
        float4 w_ideal = (lr != 0.0f) ? (w_dec - lr * upd) : w_dec;

        ulong pair0 = ulong(r) * pairs_per_row + ulong(b) * 64ul + ulong(tid) * 2ul;
        ulong pair1 = pair0 + 1ul;
        uint4 rnd0 = philox4x32_7(seed_lo, seed_hi, uint(pair0 & 0xFFFFFFFFul), uint(pair0 >> 32ul), step_lo, step_hi, n_rounds);
        uint4 rnd1 = philox4x32_7(seed_lo, seed_hi, uint(pair1 & 0xFFFFFFFFul), uint(pair1 >> 32ul), step_lo, step_hi, n_rounds);

        if (Vec4Fast) {
            if (c0 < cols) {
                ulong vec_off = (row_base + ulong(c0)) >> 2ul;
                reinterpret_cast<device ushort4*>(p_out)[vec_off] = ushort4(
                    fp32_to_bf16_sr_u16(w_ideal.x, rnd0.x & 0xFFFFu),
                    fp32_to_bf16_sr_u16(w_ideal.y, (rnd0.x >> 16u) & 0xFFFFu),
                    fp32_to_bf16_sr_u16(w_ideal.z, rnd1.x & 0xFFFFu),
                    fp32_to_bf16_sr_u16(w_ideal.w, (rnd1.x >> 16u) & 0xFFFFu)
                );
            }
        } else {
            if (v0) { p_out[row_base + ulong(c0)] = fp32_to_bf16_sr_u16(w_ideal.x, rnd0.x & 0xFFFFu); }
            if (v1) { p_out[row_base + ulong(c0 + 1u)] = fp32_to_bf16_sr_u16(w_ideal.y, (rnd0.x >> 16u) & 0xFFFFu); }
            if (v2) { p_out[row_base + ulong(c0 + 2u)] = fp32_to_bf16_sr_u16(w_ideal.z, rnd1.x & 0xFFFFu); }
            if (v3) { p_out[row_base + ulong(c0 + 3u)] = fp32_to_bf16_sr_u16(w_ideal.w, (rnd1.x >> 16u) & 0xFFFFu); }
        }

        float lm0 = v0 ? fabs(m_new.x) : 0.0f;
        float lm1 = v1 ? fabs(m_new.y) : 0.0f;
        float lm2 = v2 ? fabs(m_new.z) : 0.0f;
        float lm3 = v3 ? fabs(m_new.w) : 0.0f;
        float lm = ((lm0 != lm0) || (lm1 != lm1) || (lm2 != lm2) || (lm3 != lm3))
                       ? NAN
                       : max(max(lm0, lm1), max(lm2, lm3));
        float amax = simd_any(lm != lm) ? NAN : simd_max(lm);
        // Ensure all lanes finish reading m_sc_in before lane 0 overwrites m_sc_out.
        simdgroup_barrier(mem_flags::mem_device);
        bool is_zero = (amax == 0.0f);
        float s_new = is_zero ? 0.0f : ((amax != amax) ? NAN : max(amax * (1.0f / 127.0f), 1e-35f));
        float s_div = is_zero ? 1.0f : s_new;

        float4 raw = m_new / s_div;
        float4 sc = clamp(raw, float4(-127.0f), float4(127.0f));
        char q0 = (is_zero || (raw.x != raw.x)) ? char(0) : char(int((sc.x >= 0.0f) ? floor(sc.x + 0.5f) : ceil(sc.x - 0.5f)));
        char q1 = (is_zero || (raw.y != raw.y)) ? char(0) : char(int((sc.y >= 0.0f) ? floor(sc.y + 0.5f) : ceil(sc.y - 0.5f)));
        char q2 = (is_zero || (raw.z != raw.z)) ? char(0) : char(int((sc.z >= 0.0f) ? floor(sc.z + 0.5f) : ceil(sc.z - 0.5f)));
        char q3 = (is_zero || (raw.w != raw.w)) ? char(0) : char(int((sc.w >= 0.0f) ? floor(sc.w + 0.5f) : ceil(sc.w - 0.5f)));
        if (Vec4Fast) {
            if (c0 < cols) {
                ulong vec_off = (row_base + ulong(c0)) >> 2ul;
                reinterpret_cast<device char4*>(m_q_out)[vec_off] = char4(q0, q1, q2, q3);
            }
        } else {
            if (v0) { m_q_out[row_base + ulong(c0)] = q0; }
            if (v1) { m_q_out[row_base + ulong(c0 + 1u)] = q1; }
            if (v2) { m_q_out[row_base + ulong(c0 + 2u)] = q2; }
            if (v3) { m_q_out[row_base + ulong(c0 + 3u)] = q3; }
        }
        if (tid == 0u) {
            m_sc_out[s_row_base + ulong(b)] = s_new;
        }
    }
}

template [[host_name("zipsr_emb_rowv_dense_f32g")]]
kernel void zipsr_emb_rowv_dense_kernel<float, false, false>(
    device const ushort*, device const float*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);
template [[host_name("zipsr_emb_rowv_dense_bf16g")]]
kernel void zipsr_emb_rowv_dense_kernel<ushort, false, false>(
    device const ushort*, device const ushort*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);
template [[host_name("zipsr_emb_rowv_dense_f32g_copy")]]
kernel void zipsr_emb_rowv_dense_kernel<float, true, false>(
    device const ushort*, device const float*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);
template [[host_name("zipsr_emb_rowv_dense_bf16g_copy")]]
kernel void zipsr_emb_rowv_dense_kernel<ushort, true, false>(
    device const ushort*, device const ushort*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);
template [[host_name("zipsr_emb_rowv_dense_f32g_vec4")]]
kernel void zipsr_emb_rowv_dense_kernel<float, false, true>(
    device const ushort*, device const float*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);
template [[host_name("zipsr_emb_rowv_dense_bf16g_vec4")]]
kernel void zipsr_emb_rowv_dense_kernel<ushort, false, true>(
    device const ushort*, device const ushort*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);
template [[host_name("zipsr_emb_rowv_dense_f32g_copy_vec4")]]
kernel void zipsr_emb_rowv_dense_kernel<float, true, true>(
    device const ushort*, device const float*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);
template [[host_name("zipsr_emb_rowv_dense_bf16g_copy_vec4")]]
kernel void zipsr_emb_rowv_dense_kernel<ushort, true, true>(
    device const ushort*, device const ushort*, device const float*, device const char*, device const float*,
    device const uint*, device const float*, device const uint*, device ushort*, device float*, device char*, device float*, uint, uint);

// Kernel 4v: Block-sparse tile Muon BF16-SR writeback with strict SG-1 CWD predicate.
// 8 packed buffer slots (<= 31). Unselected entries are copied bitwise unchanged.
// Selected entries drive Philox-4x32-7 with global_gid = r * full_cols + c for
// stream-position invariance against dense Kernel 4.
template <typename OrthoT>
kernel void zipsr_muon_sparse_tile_bf16_sr_writeback_kernel(
    device const ushort* p_in       [[buffer(0)]],
    device const OrthoT* o_sub      [[buffer(1)]],
    device const int* row_lut       [[buffer(2)]],
    device const int* col_lut       [[buffer(3)]],
    device ushort* p_out            [[buffer(4)]],
    device const uint* dims_u32     [[buffer(5)]],
    device const float* fparams     [[buffer(6)]],
    device const uint* seed_step_u32 [[buffer(7)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint numel = dims_u32[0];
    if (gid >= numel) {
        return;
    }
    uint full_cols = dims_u32[1];
    uint c_sel = dims_u32[2];
    uint r = gid / full_cols;
    uint c = gid - r * full_cols;
    int r_loc = row_lut[r];
    int c_loc = col_lut[c];
    if ((r_loc < 0) || (c_loc < 0)) {
        p_out[gid] = p_in[gid];
        return;
    }
    uint sub_idx = uint(r_loc) * c_sel + uint(c_loc);
    float decay = fparams[0];
    float eff_lr = fparams[1];
    uint seed_lo = seed_step_u32[0];
    uint seed_hi = seed_step_u32[1];
    uint step_lo = seed_step_u32[2];
    uint step_hi = seed_step_u32[3];
    uint use_cwd = seed_step_u32[4];
    uint n_rounds = seed_step_u32[5];
    float p_f32 = bf16_u16_to_fp32(p_in[gid]);
    float o_f32 = load_grad_f32(o_sub[sub_idx]);
    // IEEE-754 SG-1: strict > 0.0f (no fast-math sign folding; +0.0/-0.0 do not decay).
    float eff_decay = ((use_cwd != 0u) && !((p_f32 * o_f32) > 0.0f)) ? 1.0f : decay;
    float upd = (eff_lr == 0.0f) ? 0.0f : (eff_lr * o_f32);
    float w_ideal = p_f32 * eff_decay - upd;
    uint global_gid = r * full_cols + c;
    uint4 rnd = philox4x32_7(seed_lo, seed_hi, global_gid, 0u, step_lo, step_hi, n_rounds);
    p_out[gid] = fp32_to_bf16_sr_u16(w_ideal, rnd.x & 0xFFFFu);
}

template [[host_name("zipsr_muon_sparse_tile_bf16_sr_wb_f32o")]]
kernel void zipsr_muon_sparse_tile_bf16_sr_writeback_kernel<float>(
    device const ushort*, device const float*, device const int*, device const int*,
    device ushort*, device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_sparse_tile_bf16_sr_wb_bf16o")]]
kernel void zipsr_muon_sparse_tile_bf16_sr_writeback_kernel<ushort>(
    device const ushort*, device const ushort*, device const int*, device const int*,
    device ushort*, device const uint*, device const float*, device const uint*, uint);
