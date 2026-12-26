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

// Kernel 2: Block-128 row-wise symmetric INT8-RTN (ties-to-even) + UE8M0 scale.
// Separate read-only inputs (mq_in/ms_in) and outputs (mq_out/ms_out/upd_bf16_out)
// eliminate fragile source rewriting and support future in-place buffer donation.
kernel void zipsr_muon_int8_ue8m0_kernel(
    device const float* g_in    [[buffer(0)]],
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
    uint c = bc * 128u + tid;
    bool valid = (c < cols);
    uint idx = r * cols + c;
    uint s_idx = r * n_blk + bc;

    uint g_in_bits = valid ? as_type<uint>(g_in[idx]) : 0u;
    uint g_abs_bits = g_in_bits & 0x7FFFFFFFu;
    float g_val = valid ? as_type<float>(g_in_bits) : 0.0f;
    uint ms_prev_u = ((is_first == 0u) && valid) ? uint(ms_in[s_idx]) : 127u;
    int mq_prev_i = ((is_first == 0u) && valid) ? int(mq_in[idx]) : 0;

    bool direct_g = (is_first != 0u) && (beta == 0.0f);
    bool t_near_sub = valid && (!direct_g) && (
        ((g_abs_bits > 0u) && (g_abs_bits < 0x0D800000u)) ||
        ((is_first == 0u) && (ms_prev_u < 27u))
    );
    bool t_large = valid && (!direct_g) && (
        (g_abs_bits >= 0x71800000u) || ((is_first == 0u) && (ms_prev_u >= 227u))
    );
    threadgroup uint s_flags[128];
    s_flags[tid] = (t_near_sub ? 1u : 0u) | (t_large ? 2u : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_flags[tid] |= s_flags[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool use_shift24 = ((s_flags[0] & 1u) != 0u) && ((s_flags[0] & 2u) == 0u);

    float m_prev = 0.0f;
    float g_eff = g_val;
    if (is_first == 0u && valid) {
        if (ms_prev_u == 255u) {
            m_prev = NAN;
        } else if (use_shift24) {
            m_prev = float(mq_prev_i) * exp2(float(int(ms_prev_u) - 127 + 24));
        } else if (ms_prev_u == 0u) {
            m_prev = (float(mq_prev_i) * F32_MIN_NORMAL) * 0.5f;
        } else {
            m_prev = float(mq_prev_i) * exp2(float(int(ms_prev_u) - 127));
        }
    }
    if (use_shift24 && valid) {
        g_eff = f32_from_bits_scaled24(g_in_bits);
    }
    float m_new_eff = direct_g ? g_val : (beta * m_prev + one_m_beta * g_eff);
    uint m_bits = direct_g ? g_in_bits : as_type<uint>(m_new_eff);
    uint abs_bits = m_bits & 0x7FFFFFFFu;

    threadgroup uint s_abs_bits[128];
    s_abs_bits[tid] = valid ? abs_bits : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_abs_bits[tid] = max(s_abs_bits[tid], s_abs_bits[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint amax_bits = s_abs_bits[0];
    bool is_nonfinite = (amax_bits >= 0x7F800000u);
    bool is_zero = (amax_bits == 0u);
    bool is_sub = (!is_zero) && (!is_nonfinite) && (!use_shift24) && (amax_bits < 0x00800000u);

    int exp_i = 127;
    float s_safe = 1.0f;
    if (is_nonfinite) {
        exp_i = 255;
        s_safe = 1.0f;
    } else if (!is_zero) {
        if (is_sub) {
            exp_i = 0;
            s_safe = 1.0f;
        } else {
            float amax = as_type<float>(amax_bits);
            float thresh = use_shift24 ? (MUON_NORMAL_AMAX_THRESH * 16777216.0f) : MUON_NORMAL_AMAX_THRESH;
            if (amax <= thresh) {
                exp_i = 0;
                s_safe = 1.0f;
            } else {
                float bias = use_shift24 ? 95.0f : 119.0f;
                exp_i = int(clamp(ceil(log2(amax * (256.0f / 127.0f))) + bias, 0.0f, 254.0f));
                int eff_exp = use_shift24 ? (exp_i - 127 + 24) : (exp_i - 127);
                s_safe = exp2(float(eff_exp));
            }
        }
    }

    // Ensure all threads finish reading ms_in/mq_in before any aliased writes.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0u) {
        ms_out[s_idx] = uchar(exp_i & 0xFF);
    }
    if (valid) {
        float m_unscaled = use_shift24 ? (m_new_eff * exp2(-24.0f)) : m_new_eff;
        float upd_in = (nesterov != 0u) ? (one_m_beta * g_val + beta * m_unscaled) : m_unscaled;
        if (is_nonfinite) {
            mq_out[idx] = char(0);
        } else {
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
            mq_out[idx] = char(int(rounded));
        }
        upd_bf16_out[idx] = fp32_to_bf16_rtn_u16(upd_in);
    }
}

// Kernel 3: Block-128 NF4 + Dyn4 division-free ZipSR-AdamW BF16-SR step.
// One threadgroup of 128 threads handles one 128-element block (64 packed bytes).
// Separate read-only input slots (0..5) and output slots (6..10) allow safe aliasing
// (in == out via is_donatable() + copy_shared_buffer) AND safe non-donated fallback.
kernel void zipsr_adamw_nf4_dyn4_step_kernel(
    device const ushort* p_in   [[buffer(0)]],
    device const float* g_in    [[buffer(1)]],
    device const uchar* mq_in   [[buffer(2)]],
    device const float* ms_in   [[buffer(3)]],
    device const uchar* vq_in   [[buffer(4)]],
    device const float* vs_in   [[buffer(5)]],
    device ushort* p_out        [[buffer(6)]],
    device uchar* mq_out        [[buffer(7)]],
    device float* ms_out        [[buffer(8)]],
    device uchar* vq_out        [[buffer(9)]],
    device float* vs_out        [[buffer(10)]],
    constant uint& numel        [[buffer(11)]],
    constant float& lr          [[buffer(12)]],
    constant float& beta1       [[buffer(13)]],
    constant float& beta2       [[buffer(14)]],
    constant float& eps         [[buffer(15)]],
    constant float& weight_decay [[buffer(16)]],
    constant float& inv_bc1     [[buffer(17)]],
    constant float& inv_sqrt_bc2 [[buffer(18)]],
    constant float& one_m_beta1 [[buffer(19)]],
    constant float& one_m_beta2 [[buffer(20)]],
    constant float& lr_wd_host  [[buffer(21)]],
    constant uint& seed_lo      [[buffer(22)]],
    constant uint& seed_hi      [[buffer(23)]],
    constant uint& step_lo      [[buffer(24)]],
    constant uint& step_hi      [[buffer(25)]],
    constant uint& is_first     [[buffer(26)]],
    constant uint& use_cautious [[buffer(27)]],
    constant uint& m_nf4_sr     [[buffer(28)]],
    constant uint& n_rounds     [[buffer(29)]],
    constant float& cautious_min_phi [[buffer(30)]],
    uint blk_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    threadgroup float s_m[128];
    threadgroup float s_v[128];
    threadgroup uint s_qm[128];
    threadgroup uint s_qv[128];

    // Threadgroup-uniform guard so all 128 threads reach every barrier together.
    if (blk_id * 128u >= numel) {
        return;
    }
    uint idx = blk_id * 128u + tid;
    bool valid = (idx < numel);
    uint pair_idx = idx >> 1u;
    uint is_hi = idx & 1u;

    // Load all inputs into registers before any output store (race-free when in == out).
    float w_f32 = valid ? bf16_u16_to_fp32(p_in[idx]) : 0.0f;
    float g_f32 = valid ? load_grad_f32(g_in[idx]) : 0.0f;

    float m_prev = 0.0f;
    float v_prev = 0.0f;
    if (is_first == 0u && valid) {
        uint mp = uint(mq_in[pair_idx]);
        uint vp = uint(vq_in[pair_idx]);
        uint mq_code = is_hi ? ((mp >> 4u) & 0xFu) : (mp & 0xFu);
        uint vq_code = is_hi ? ((vp >> 4u) & 0xFu) : (vp & 0xFu);
        m_prev = NF4_LEVELS[mq_code] * ms_in[blk_id];
        v_prev = DYN4_LEVELS[vq_code] * vs_in[blk_id];
    }

    float m_new = beta1 * m_prev + one_m_beta1 * g_f32;
    float v_new = beta2 * v_prev + one_m_beta2 * (g_f32 * g_f32);
    float v_pos = max(v_new, 0.0f);
    float sqrt_v_bc2 = sqrt(v_pos) * inv_sqrt_bc2;
    float den = sqrt_v_bc2 + eps;
    float inv_den = 1.0f / den;
    float upd = (m_new * inv_bc1) * inv_den;

    // Optional Cautious Block-128 sign mask (matches apply_cautious_block128).
    bool aligned = valid && ((m_new * g_f32) > 0.0f);
    s_m[tid] = aligned ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (use_cautious != 0u) {
        for (uint stride = 64u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_m[tid] += s_m[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float phi = max(s_m[0] * (1.0f / 128.0f), cautious_min_phi);
        upd = aligned ? (upd / phi) : 0.0f;
    }

    uint4 r = philox4x32_7(seed_lo, seed_hi, pair_idx, 0u, step_lo, step_hi, n_rounds);
    uint r16 = is_hi ? ((r.x >> 16u) & 0xFFFFu) : (r.x & 0xFFFFu);
    float w_dec = w_f32 - lr_wd_host * w_f32;
    float w_ideal = (lr != 0.0f) ? (w_dec - lr * upd) : w_dec;

    // Finish reading all threadgroup inputs (including odd/even neighbor mq_in/vq_in & ms_in/vs_in)
    // before writing back to potentially aliased output buffers.
    s_m[tid] = valid ? fabs(m_new) : 0.0f;
    s_v[tid] = valid ? v_pos : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_m[tid] = max(s_m[tid], s_m[tid + stride]);
            s_v[tid] = max(s_v[tid], s_v[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_sc_new = clamp(s_m[0], GUARDED_ABSMAX_EPS, FP32_MAX_VAL);
    float v_sc_new = clamp(s_v[0], GUARDED_ABSMAX_EPS, FP32_MAX_VAL);
    float inv_m_sc = 1.0f / m_sc_new;
    float inv_v_sc = 1.0f / v_sc_new;
    float scale_sqrt_bc2 = sqrt(v_sc_new) * inv_sqrt_bc2;
    float inv_scale_sqrt_bc2 = 1.0f / max(scale_sqrt_bc2, 1e-30f);

    uint qm = 0u;
    if (m_nf4_sr != 0u) {
        float um = float(is_hi ? ((r.w >> 16u) & 0xFFFFu) : (r.w & 0xFFFFu)) * 1.52587890625e-05f;
        qm = quantize_nf4_sr_code(m_new, inv_m_sc, um);
    } else {
        qm = quantize_nf4_rtn_code(m_new, inv_m_sc);
    }
    uint rv = is_hi ? ((r.z >> 8u) & 0xFFFFFFu) : ((r.y >> 8u) & 0xFFFFFFu);
    float uv = float(rv) * 5.960464477539063e-08f;
    uint qv = dyn4_sr_quant_nodiv(
        v_pos, sqrt_v_bc2, inv_den, v_sc_new, inv_v_sc,
        scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, uv
    );
    s_qm[tid] = valid ? (qm & 0xFu) : 0u;
    s_qv[tid] = valid ? (qv & 0xFu) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    if (valid) {
        p_out[idx] = fp32_to_bf16_sr_u16(w_ideal, r16);
    }
    if (tid == 0u) {
        ms_out[blk_id] = m_sc_new;
        vs_out[blk_id] = v_sc_new;
    }
    if (is_hi == 0u && valid) {
        mq_out[pair_idx] = uchar(s_qm[tid] | (s_qm[tid + 1u] << 4u));
        vq_out[pair_idx] = uchar(s_qv[tid] | (s_qv[tid + 1u] << 4u));
    }
}
