// Copyright 2026 A2O Labs (Apache-2.0).
// Embedding Metal 3.1 kernels: Mode A dense emb_rowv (K5) and Mode B lazy emb_rowv.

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


// ============================================================================
// Helper: Mode B lazy row coasting awake transition (s == 0 guarded against 0/0 NaN)
// ============================================================================
inline float emb_lazy_v_tilde_inv(float v_s, uint s, float beta2, float eps) {
    if (s == 0u) {
        return 0.0f;
    }
    float bc2_s = max(1.0f - pow(beta2, float(s)), 1e-30f);
    return 1.0f / (sqrt(max(v_s, 0.0f) / bc2_s) + eps);
}

inline void emb_lazy_update_block(
    uint r,
    uint b,
    uint cols,
    uint n_blk,
    ulong row_base,
    ulong g_row_base,
    ulong s_row_base,
    uint tid,
    uint s_prev_step,
    uint cur_step,
    float d_wd,
    float alpha_coast,
    float b1_pow,
    float inv_v_tilde,
    float v_new,
    float lr,
    float beta1,
    float one_m_beta1,
    float inv_bc1,
    float inv_sqrt_bc2,
    float eps,
    float lr_wd,
    uint seed_lo,
    uint seed_hi,
    uint step_lo,
    uint step_hi,
    uint n_rounds,
    device const ushort* p_in,
    device const float* g_row,
    bool use_bf16_g,
    device const ushort* g_row_bf16,
    device const char* m_q_in,
    device const float* m_sc_in,
    device ushort* p_out,
    device char* m_q_out,
    device float* m_sc_out
) {
    uint c0 = b * 128u + tid * 4u;
    float s_prev = (s_prev_step == 0u) ? 0.0f : m_sc_in[s_row_base + ulong(b)];
    float v_pos = (v_new != v_new) ? NAN : max(v_new, 0.0f);
    float inv_den = 1.0f / (sqrt(v_pos) * inv_sqrt_bc2 + eps);
    ulong pairs_per_row = (ulong(cols) + 1ul) >> 1ul;
    bool has_coast = (s_prev_step > 0u) && (cur_step - 1u > s_prev_step);

    float4 g_v = float4(0.0f);
    float4 w_aw = float4(0.0f);
    float4 m_aw = float4(0.0f);
    bool v_mask[4];
    for (uint k = 0u; k < 4u; ++k) {
        uint ck = c0 + k;
        v_mask[k] = (ck < cols);
        if (v_mask[k]) {
            ulong idx = row_base + ulong(ck);
            ulong g_idx = g_row_base + ulong(ck);
            float gk = use_bf16_g ? bf16_u16_to_fp32(g_row_bf16[g_idx]) : g_row[g_idx];
            float wk = bf16_u16_to_fp32(p_in[idx]);
            float mk = (s_prev_step > 0u) ? (float(m_q_in[idx]) * s_prev) : 0.0f;
            float w_k_aw = has_coast ? (d_wd * wk - alpha_coast * (mk * inv_v_tilde)) : (d_wd * wk);
            float m_k_aw = (s_prev_step > 0u) ? (b1_pow * mk) : 0.0f;
            g_v[k] = gk;
            w_aw[k] = w_k_aw;
            m_aw[k] = m_k_aw;
        }
    }

    float4 m_new = beta1 * m_aw + one_m_beta1 * g_v;
    float4 upd = (m_new * inv_bc1) * inv_den;
    float4 w_dec = w_aw - lr_wd * w_aw;
    float4 w_ideal = (lr != 0.0f) ? (w_dec - lr * upd) : w_dec;

    ulong pair0 = ulong(r) * pairs_per_row + ulong(b) * 64ul + ulong(tid) * 2ul;
    ulong pair1 = pair0 + 1ul;
    uint4 rnd0 = philox4x32_7(seed_lo, seed_hi, uint(pair0 & 0xFFFFFFFFul), uint(pair0 >> 32ul), step_lo, step_hi, n_rounds);
    uint4 rnd1 = philox4x32_7(seed_lo, seed_hi, uint(pair1 & 0xFFFFFFFFul), uint(pair1 >> 32ul), step_lo, step_hi, n_rounds);
    if (v_mask[0]) { p_out[row_base + ulong(c0)] = fp32_to_bf16_sr_u16(w_ideal.x, rnd0.x & 0xFFFFu); }
    if (v_mask[1]) { p_out[row_base + ulong(c0 + 1u)] = fp32_to_bf16_sr_u16(w_ideal.y, (rnd0.x >> 16u) & 0xFFFFu); }
    if (v_mask[2]) { p_out[row_base + ulong(c0 + 2u)] = fp32_to_bf16_sr_u16(w_ideal.z, rnd1.x & 0xFFFFu); }
    if (v_mask[3]) { p_out[row_base + ulong(c0 + 3u)] = fp32_to_bf16_sr_u16(w_ideal.w, (rnd1.x >> 16u) & 0xFFFFu); }

    float lm = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        if (v_mask[k]) {
            float ak = fabs(m_new[k]);
            lm = ((lm != lm) || (ak != ak)) ? NAN : max(lm, ak);
        }
    }
    float amax = simd_any(lm != lm) ? NAN : simd_max(lm);
    // Ensure all lanes finish reading m_sc_in before lane 0 overwrites m_sc_out.
    simdgroup_barrier(mem_flags::mem_device);
    bool is_zero = (amax == 0.0f);
    float s_new = is_zero ? 0.0f : ((amax != amax) ? NAN : max(amax * (1.0f / 127.0f), 1e-35f));
    float s_div = is_zero ? 1.0f : s_new;
    for (uint k = 0u; k < 4u; ++k) {
        if (v_mask[k]) {
            float raw = m_new[k] / s_div;
            float sc = clamp(raw, -127.0f, 127.0f);
            float qf = (sc >= 0.0f) ? floor(sc + 0.5f) : ceil(sc - 0.5f);
            m_q_out[row_base + ulong(c0 + k)] = (is_zero || (raw != raw)) ? char(0) : char(int(qf));
        }
    }
    if (tid == 0u) {
        m_sc_out[s_row_base + ulong(b)] = s_new;
    }
}

// ============================================================================
// Mode B Lazy 1D Kernel (U >= 512 || cols < 2048), TG=32, 0 shared memory
// ============================================================================
template <typename GradT>
[[max_total_threads_per_threadgroup(32)]]
kernel void zipsr_emb_rowv_lazy_1d_kernel(
    device const ushort* p_in       [[buffer(0)]],
    device const GradT* g_uniq      [[buffer(1)]],
    device const uint* uniq_ids     [[buffer(2)]],
    device const float* v_row_in    [[buffer(3)]],
    device const char* m_q_in       [[buffer(4)]],
    device const float* m_sc_in     [[buffer(5)]],
    device const uint* last_step_in [[buffer(6)]],
    device const float* d_wd_tbl    [[buffer(7)]],
    device const float* alpha_tbl   [[buffer(8)]],
    device const float* b1_tbl      [[buffer(9)]],
    device const float* b2_tbl      [[buffer(10)]],
    device const uint* dims_u       [[buffer(11)]],
    device const float* fparams     [[buffer(12)]],
    device ushort* p_out            [[buffer(13)]],
    device float* v_row_out         [[buffer(14)]],
    device char* m_q_out            [[buffer(15)]],
    device float* m_sc_out          [[buffer(16)]],
    device uint* last_step_out      [[buffer(17)]],
    uint u_idx                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // dims_u: [U, V, D, n_blk, seed_lo, seed_hi, cur_step, n_rounds]
    uint u_count = dims_u[0];
    if (u_idx >= u_count) {
        return;
    }
    uint r = uniq_ids[u_idx];
    uint rows = dims_u[1];
    if (r >= rows) {
        return;
    }
    uint cols = dims_u[2];
    uint n_blk = dims_u[3];
    uint seed_lo = dims_u[4];
    uint seed_hi = dims_u[5];
    uint cur_step = dims_u[6];
    uint n_rounds = dims_u[7];

    // fparams: [lr, beta1, one_m_beta1, beta2, one_m_beta2, inv_bc1, inv_sqrt_bc2, eps, lr_wd, inv_cols]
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

    ulong row_base = ulong(r) * ulong(cols);
    ulong g_row_base = ulong(u_idx) * ulong(cols);
    ulong s_row_base = ulong(r) * ulong(n_blk);

    // Ascending block summation tree matches 2D Pass-2 bit-for-bit.
    float sum_g2 = 0.0f;
    for (uint b = 0u; b < n_blk; ++b) {
        uint c0 = b * 128u + tid * 4u;
        float blk_local = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            uint ck = c0 + k;
            if (ck < cols) {
                float gk = load_grad_f32(g_uniq[g_row_base + ulong(ck)]);
                blk_local += gk * gk;
            }
        }
        sum_g2 += simd_sum(blk_local);
    }

    uint s_prev_step = last_step_in[r];
    float v_prev = (s_prev_step == 0u) ? 0.0f : v_row_in[r];
    uint tbl_idx = min(s_prev_step, cur_step - 1u);
    float d_wd = (cur_step > 1u && s_prev_step < cur_step - 1u) ? d_wd_tbl[tbl_idx] : 1.0f;
    float alpha_c = (s_prev_step > 0u && cur_step > 1u && s_prev_step < cur_step - 1u) ? alpha_tbl[tbl_idx] : 0.0f;
    float b1_pow = (s_prev_step > 0u && cur_step > 1u && s_prev_step < cur_step - 1u) ? b1_tbl[tbl_idx] : ((s_prev_step > 0u) ? 1.0f : 0.0f);
    float b2_pow = (s_prev_step > 0u && cur_step > 1u && s_prev_step < cur_step - 1u) ? b2_tbl[tbl_idx] : ((s_prev_step > 0u) ? 1.0f : 0.0f);
    float inv_vt = emb_lazy_v_tilde_inv(v_prev, s_prev_step, beta2, eps);

    simdgroup_barrier(mem_flags::mem_device);

    float v_aw = (s_prev_step > 0u) ? (b2_pow * v_prev) : 0.0f;
    float v_new = beta2 * v_aw + one_m_beta2 * (sum_g2 * inv_cols);
    if (tid == 0u) {
        v_row_out[r] = v_new;
        last_step_out[r] = cur_step;
    }

    constexpr bool is_bf16 = sizeof(GradT) == 2;
    device const float* g_f32_ptr = is_bf16 ? nullptr : reinterpret_cast<device const float*>(g_uniq);
    device const ushort* g_bf16_ptr = is_bf16 ? reinterpret_cast<device const ushort*>(g_uniq) : nullptr;
    for (uint b = 0u; b < n_blk; ++b) {
        emb_lazy_update_block(
            r, b, cols, n_blk, row_base, g_row_base, s_row_base, tid, s_prev_step, cur_step,
            d_wd, alpha_c, b1_pow, inv_vt, v_new, lr, beta1, one_m_beta1,
            inv_bc1, inv_sqrt_bc2, eps, lr_wd, seed_lo, seed_hi, cur_step, 0u, n_rounds,
            p_in, g_f32_ptr, is_bf16, g_bf16_ptr, m_q_in, m_sc_in, p_out, m_q_out, m_sc_out
        );
    }
}

template [[host_name("zipsr_emb_rowv_lazy_1d_f32g")]]
kernel void zipsr_emb_rowv_lazy_1d_kernel<float>(
    device const ushort*, device const float*, device const uint*, device const float*,
    device const char*, device const float*, device const uint*, device const float*,
    device const float*, device const float*, device const float*, device const uint*,
    device const float*, device ushort*, device float*, device char*, device float*,
    device uint*, uint, uint);
template [[host_name("zipsr_emb_rowv_lazy_1d_bf16g")]]
kernel void zipsr_emb_rowv_lazy_1d_kernel<ushort>(
    device const ushort*, device const ushort*, device const uint*, device const float*,
    device const char*, device const float*, device const uint*, device const float*,
    device const float*, device const float*, device const float*, device const uint*,
    device const float*, device ushort*, device float*, device char*, device float*,
    device uint*, uint, uint);

// ============================================================================
// Mode B Lazy 2D Pass 1a (U < 512 && cols >= 2048): per-block g^2 only
// ============================================================================
template <typename GradT>
[[max_total_threads_per_threadgroup(32)]]
kernel void zipsr_emb_rowv_lazy_2d_p1_kernel(
    device const GradT* g_uniq      [[buffer(0)]],
    device const uint* uniq_ids     [[buffer(1)]],
    device const uint* dims_u       [[buffer(2)]],
    device float* blk_g2_scratch    [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint u_idx = tgid.x;
    uint b = tgid.y;
    if (u_idx >= dims_u[0] || b >= dims_u[3]) {
        return;
    }
    uint r = uniq_ids[u_idx];
    if (r >= dims_u[1]) {
        return;
    }
    uint cols = dims_u[2];
    uint n_blk = dims_u[3];
    ulong g_row_base = ulong(u_idx) * ulong(cols);
    uint c0 = b * 128u + tid * 4u;
    float blk_local = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        uint ck = c0 + k;
        if (ck < cols) {
            float gk = load_grad_f32(g_uniq[g_row_base + ulong(ck)]);
            blk_local += gk * gk;
        }
    }
    float blk_sum = simd_sum(blk_local);
    if (tid == 0u) {
        blk_g2_scratch[ulong(u_idx) * ulong(n_blk) + ulong(b)] = blk_sum;
    }
}

template [[host_name("zipsr_emb_rowv_lazy_2d_p1_f32g")]]
kernel void zipsr_emb_rowv_lazy_2d_p1_kernel<float>(
    device const float*, device const uint*, device const uint*, device float*, uint2, uint);
template [[host_name("zipsr_emb_rowv_lazy_2d_p1_bf16g")]]
kernel void zipsr_emb_rowv_lazy_2d_p1_kernel<ushort>(
    device const ushort*, device const uint*, device const uint*, device float*, uint2, uint);

// ============================================================================
// Mode B Lazy 2D Pass 1b (1 TG per row): single update of v_row/last_step +
// emit read-only per-row scalars for Pass 2 (prevents cross-TG WAR races).
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void zipsr_emb_rowv_lazy_2d_row_scalars(
    device const uint* uniq_ids     [[buffer(0)]],
    device const float* v_row_in    [[buffer(1)]],
    device const uint* last_step_in [[buffer(2)]],
    device const float* d_wd_tbl    [[buffer(3)]],
    device const float* alpha_tbl   [[buffer(4)]],
    device const float* b1_tbl      [[buffer(5)]],
    device const float* b2_tbl      [[buffer(6)]],
    device const uint* dims_u       [[buffer(7)]],
    device const float* fparams     [[buffer(8)]],
    device const float* blk_g2      [[buffer(9)]],
    device float* v_row_out         [[buffer(10)]],
    device uint* last_step_out      [[buffer(11)]],
    device float* row_scalars_out   [[buffer(12)]],
    device uint* row_sprev_out      [[buffer(13)]],
    uint u_idx                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (u_idx >= dims_u[0]) {
        return;
    }
    uint r = uniq_ids[u_idx];
    if (r >= dims_u[1]) {
        return;
    }
    uint n_blk = dims_u[3];
    uint cur_step = dims_u[6];
    float beta2 = fparams[3];
    float one_m_beta2 = fparams[4];
    float inv_sqrt_bc2 = fparams[6];
    float eps = fparams[7];
    float inv_cols = fparams[9];

    float sum_g2 = 0.0f;
    ulong g2_base = ulong(u_idx) * ulong(n_blk);
    for (uint kb = 0u; kb < n_blk; ++kb) {
        sum_g2 += blk_g2[g2_base + ulong(kb)];
    }

    uint s_prev_step = last_step_in[r];
    float v_prev = (s_prev_step == 0u) ? 0.0f : v_row_in[r];
    simdgroup_barrier(mem_flags::mem_device);

    uint tbl_idx = min(s_prev_step, cur_step - 1u);
    bool is_coast = (cur_step > 1u && s_prev_step < cur_step - 1u);
    float d_wd = is_coast ? d_wd_tbl[tbl_idx] : 1.0f;
    float alpha_c = (s_prev_step > 0u && is_coast) ? alpha_tbl[tbl_idx] : 0.0f;
    float b1_pow = (s_prev_step > 0u && is_coast) ? b1_tbl[tbl_idx] : ((s_prev_step > 0u) ? 1.0f : 0.0f);
    float b2_pow = (s_prev_step > 0u && is_coast) ? b2_tbl[tbl_idx] : ((s_prev_step > 0u) ? 1.0f : 0.0f);
    float inv_vt = emb_lazy_v_tilde_inv(v_prev, s_prev_step, beta2, eps);

    float v_aw = (s_prev_step > 0u) ? (b2_pow * v_prev) : 0.0f;
    float v_new = beta2 * v_aw + one_m_beta2 * (sum_g2 * inv_cols);
    float v_pos = (v_new != v_new) ? NAN : max(v_new, 0.0f);
    float inv_den = 1.0f / (sqrt(v_pos) * inv_sqrt_bc2 + eps);

    if (tid == 0u) {
        v_row_out[r] = v_new;
        last_step_out[r] = cur_step;
        ulong sc_base = ulong(u_idx) * 6ul;
        row_scalars_out[sc_base + 0ul] = inv_den;
        row_scalars_out[sc_base + 1ul] = d_wd;
        row_scalars_out[sc_base + 2ul] = alpha_c;
        row_scalars_out[sc_base + 3ul] = b1_pow;
        row_scalars_out[sc_base + 4ul] = inv_vt;
        row_scalars_out[sc_base + 5ul] = v_new;
        row_sprev_out[u_idx] = s_prev_step;
    }
}

// ============================================================================
// Mode B Lazy 2D Pass 2: read-only row_scalars/row_sprev -> never touches
// v_row or last_step buffers (0-bit identical to 1D kernel).
// ============================================================================
template <typename GradT>
[[max_total_threads_per_threadgroup(32)]]
kernel void zipsr_emb_rowv_lazy_2d_p2_kernel(
    device const ushort* p_in       [[buffer(0)]],
    device const GradT* g_uniq      [[buffer(1)]],
    device const uint* uniq_ids     [[buffer(2)]],
    device const char* m_q_in       [[buffer(3)]],
    device const float* m_sc_in     [[buffer(4)]],
    device const uint* dims_u       [[buffer(5)]],
    device const float* fparams     [[buffer(6)]],
    device const float* row_scalars [[buffer(7)]],
    device const uint* row_sprev    [[buffer(8)]],
    device ushort* p_out            [[buffer(9)]],
    device char* m_q_out            [[buffer(10)]],
    device float* m_sc_out          [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint u_idx = tgid.x;
    uint b = tgid.y;
    if (u_idx >= dims_u[0] || b >= dims_u[3]) {
        return;
    }
    uint r = uniq_ids[u_idx];
    if (r >= dims_u[1]) {
        return;
    }
    uint cols = dims_u[2];
    uint n_blk = dims_u[3];
    uint seed_lo = dims_u[4];
    uint seed_hi = dims_u[5];
    uint cur_step = dims_u[6];
    uint n_rounds = dims_u[7];

    float lr = fparams[0];
    float beta1 = fparams[1];
    float one_m_beta1 = fparams[2];
    float inv_bc1 = fparams[5];
    float inv_sqrt_bc2 = fparams[6];
    float eps = fparams[7];
    float lr_wd = fparams[8];

    ulong sc_base = ulong(u_idx) * 6ul;
    uint s_prev_step = row_sprev[u_idx];
    float d_wd = row_scalars[sc_base + 1ul];
    float alpha_c = row_scalars[sc_base + 2ul];
    float b1_pow = row_scalars[sc_base + 3ul];
    float inv_vt = row_scalars[sc_base + 4ul];
    float v_new = row_scalars[sc_base + 5ul];

    ulong row_base = ulong(r) * ulong(cols);
    ulong g_row_base = ulong(u_idx) * ulong(cols);
    ulong s_row_base = ulong(r) * ulong(n_blk);
    constexpr bool is_bf16 = sizeof(GradT) == 2;
    device const float* g_f32_ptr = is_bf16 ? nullptr : reinterpret_cast<device const float*>(g_uniq);
    device const ushort* g_bf16_ptr = is_bf16 ? reinterpret_cast<device const ushort*>(g_uniq) : nullptr;
    emb_lazy_update_block(
        r, b, cols, n_blk, row_base, g_row_base, s_row_base, tid, s_prev_step, cur_step,
        d_wd, alpha_c, b1_pow, inv_vt, v_new, lr, beta1, one_m_beta1,
        inv_bc1, inv_sqrt_bc2, eps, lr_wd, seed_lo, seed_hi, cur_step, 0u, n_rounds,
        p_in, g_f32_ptr, is_bf16, g_bf16_ptr, m_q_in, m_sc_in, p_out, m_q_out, m_sc_out
    );
}

template [[host_name("zipsr_emb_rowv_lazy_2d_p2_f32g")]]
kernel void zipsr_emb_rowv_lazy_2d_p2_kernel<float>(
    device const ushort*, device const float*, device const uint*, device const char*,
    device const float*, device const uint*, device const float*, device const float*,
    device const uint*, device ushort*, device char*, device float*, uint2, uint);
template [[host_name("zipsr_emb_rowv_lazy_2d_p2_bf16g")]]
kernel void zipsr_emb_rowv_lazy_2d_p2_kernel<ushort>(
    device const ushort*, device const ushort*, device const uint*, device const char*,
    device const float*, device const uint*, device const float*, device const float*,
    device const uint*, device ushort*, device char*, device float*, uint2, uint);

// ============================================================================
// Mode B Lazy Idempotent Flush Kernel (rows with last_step >= target_step untouched)
// ============================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void zipsr_emb_rowv_lazy_flush(
    device const ushort* p_in       [[buffer(0)]],
    device const float* v_row_in    [[buffer(1)]],
    device const char* m_q_in       [[buffer(2)]],
    device const float* m_sc_in     [[buffer(3)]],
    device const uint* last_step_in [[buffer(4)]],
    device const float* d_wd_tbl    [[buffer(5)]],
    device const float* alpha_tbl   [[buffer(6)]],
    device const float* b1_tbl      [[buffer(7)]],
    device const float* b2_tbl      [[buffer(8)]],
    device const uint* dims_u       [[buffer(9)]],
    device const float* fparams     [[buffer(10)]],
    device ushort* p_out            [[buffer(11)]],
    device float* v_row_out         [[buffer(12)]],
    device char* m_q_out            [[buffer(13)]],
    device float* m_sc_out          [[buffer(14)]],
    device uint* last_step_out      [[buffer(15)]],
    uint r                          [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // dims_u: [V, D, n_blk, target_step, seed_lo, seed_hi, n_rounds]
    uint rows = dims_u[0];
    if (r >= rows) {
        return;
    }
    uint target_step = dims_u[3];
    uint s_prev_step = last_step_in[r];
    if (s_prev_step >= target_step) {
        return;
    }
    uint cols = dims_u[1];
    uint n_blk = dims_u[2];
    uint seed_lo = dims_u[4];
    uint seed_hi = dims_u[5];
    uint n_rounds = dims_u[6];
    float beta2 = fparams[0];
    float eps = fparams[1];

    float v_prev = (s_prev_step == 0u) ? 0.0f : v_row_in[r];
    float d_wd = d_wd_tbl[s_prev_step];
    float alpha_c = (s_prev_step > 0u) ? alpha_tbl[s_prev_step] : 0.0f;
    float b1_pow = (s_prev_step > 0u) ? b1_tbl[s_prev_step] : 0.0f;
    float b2_pow = (s_prev_step > 0u) ? b2_tbl[s_prev_step] : 0.0f;
    float inv_vt = emb_lazy_v_tilde_inv(v_prev, s_prev_step, beta2, eps);

    simdgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        v_row_out[r] = (s_prev_step > 0u) ? (b2_pow * v_prev) : 0.0f;
        last_step_out[r] = target_step;
    }
    ulong row_base = ulong(r) * ulong(cols);
    ulong s_row_base = ulong(r) * ulong(n_blk);
    ulong pairs_per_row = (ulong(cols) + 1ul) >> 1ul;
    for (uint b = 0u; b < n_blk; ++b) {
        uint c0 = b * 128u + tid * 4u;
        float s_prev = (s_prev_step == 0u) ? 0.0f : m_sc_in[s_row_base + ulong(b)];
        float4 w_aw = float4(0.0f);
        float4 m_aw = float4(0.0f);
        bool v_mask[4];
        for (uint k = 0u; k < 4u; ++k) {
            uint ck = c0 + k;
            v_mask[k] = (ck < cols);
            if (v_mask[k]) {
                ulong idx = row_base + ulong(ck);
                float wk = bf16_u16_to_fp32(p_in[idx]);
                float mk = (s_prev_step > 0u) ? (float(m_q_in[idx]) * s_prev) : 0.0f;
                w_aw[k] = (s_prev_step > 0u) ? (d_wd * wk - alpha_c * (mk * inv_vt)) : (d_wd * wk);
                m_aw[k] = (s_prev_step > 0u) ? (b1_pow * mk) : 0.0f;
            }
        }
        ulong pair0 = ulong(r) * pairs_per_row + ulong(b) * 64ul + ulong(tid) * 2ul;
        ulong pair1 = pair0 + 1ul;
        uint4 rnd0 = philox4x32_7(seed_lo, seed_hi, uint(pair0 & 0xFFFFFFFFul), uint(pair0 >> 32ul), target_step, 0u, n_rounds);
        uint4 rnd1 = philox4x32_7(seed_lo, seed_hi, uint(pair1 & 0xFFFFFFFFul), uint(pair1 >> 32ul), target_step, 0u, n_rounds);
        if (v_mask[0]) { p_out[row_base + ulong(c0)] = fp32_to_bf16_sr_u16(w_aw.x, rnd0.x & 0xFFFFu); }
        if (v_mask[1]) { p_out[row_base + ulong(c0 + 1u)] = fp32_to_bf16_sr_u16(w_aw.y, (rnd0.x >> 16u) & 0xFFFFu); }
        if (v_mask[2]) { p_out[row_base + ulong(c0 + 2u)] = fp32_to_bf16_sr_u16(w_aw.z, rnd1.x & 0xFFFFu); }
        if (v_mask[3]) { p_out[row_base + ulong(c0 + 3u)] = fp32_to_bf16_sr_u16(w_aw.w, (rnd1.x >> 16u) & 0xFFFFu); }
        float lm = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            if (v_mask[k]) {
                float ak = fabs(m_aw[k]);
                lm = ((lm != lm) || (ak != ak)) ? NAN : max(lm, ak);
            }
        }
        float amax = simd_any(lm != lm) ? NAN : simd_max(lm);
        bool is_zero = (amax == 0.0f);
        float s_new = is_zero ? 0.0f : ((amax != amax) ? NAN : max(amax * (1.0f / 127.0f), 1e-35f));
        float s_div = is_zero ? 1.0f : s_new;
        for (uint k = 0u; k < 4u; ++k) {
            if (v_mask[k]) {
                float raw = m_aw[k] / s_div;
                float sc = clamp(raw, -127.0f, 127.0f);
                float qf = (sc >= 0.0f) ? floor(sc + 0.5f) : ceil(sc - 0.5f);
                m_q_out[row_base + ulong(c0 + k)] = (is_zero || (raw != raw)) ? char(0) : char(int(qf));
            }
        }
        if (tid == 0u) {
            m_sc_out[s_row_base + ulong(b)] = s_new;
        }
    }
}

