// Copyright 2026 A2O Labs (Apache-2.0).
// Companion Metal 3.1 translation unit appended to zipsr_metal.metal at compile time
// (both Path A metallib and Path B runtime safe+precise compilation).
// Contains: Mode B lazy emb_rowv (1D/2D/flush), Muon norm-fused K2, 3D MoE indexed
// writeback, and upper-triangle mirrored simdgroup_float8x8 bf16_syrk.

#include <metal_simdgroup_matrix>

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

// ============================================================================
// Muon Kernel 2 with fused per-block sum(upd^2) reduction (eliminates x32)
// ============================================================================
template <typename GradT>
kernel void zipsr_muon_int8_ue8m0_norm_kernel(
    device const GradT* g_in    [[buffer(0)]],
    device const char* mq_in    [[buffer(1)]],
    device const uchar* ms_in   [[buffer(2)]],
    device char* mq_out         [[buffer(3)]],
    device uchar* ms_out        [[buffer(4)]],
    device ushort* upd_bf16_out [[buffer(5)]],
    device float* blk_sq_out    [[buffer(6)]],
    device const uint* dims     [[buffer(7)]],
    device const float* fparams [[buffer(8)]],
    device const uint* uparams  [[buffer(9)]],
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
    ulong idx0 = ulong(r) * ulong(cols) + ulong(c0);
    ulong idx1 = idx0 + 1ul;
    ulong s_idx = ulong(r) * ulong(n_blk) + ulong(bc);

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
    uint sg_flags = simd_or((t_near_sub ? 1u : 0u) | (t_large ? 2u : 0u));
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
    threadgroup float s_sq_f[2];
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
    float sq_local = 0.0f;
    if (valid0) {
        float m_u0 = use_shift24 ? (m_new0 * exp2(-24.0f)) : m_new0;
        float upd0 = (nesterov != 0u) ? (one_m_beta * g_val0 + beta * m_u0) : m_u0;
        mq_out[idx0] = muon_quant_i8_elem(m_new0, m_bits0, abs0, exp_i, s_safe, use_shift24, is_nonfinite);
        upd_bf16_out[idx0] = fp32_to_bf16_rtn_u16(upd0);
        sq_local += upd0 * upd0;
    }
    if (valid1) {
        float m_u1 = use_shift24 ? (m_new1 * exp2(-24.0f)) : m_new1;
        float upd1 = (nesterov != 0u) ? (one_m_beta * g_val1 + beta * m_u1) : m_u1;
        mq_out[idx1] = muon_quant_i8_elem(m_new1, m_bits1, abs1, exp_i, s_safe, use_shift24, is_nonfinite);
        upd_bf16_out[idx1] = fp32_to_bf16_rtn_u16(upd1);
        sq_local += upd1 * upd1;
    }
    float sg_sq = simd_sum(sq_local);
    if (lane == 0u) {
        s_sq_f[sg_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        blk_sq_out[s_idx] = s_sq_f[0] + s_sq_f[1];
    }
}

template [[host_name("zipsr_muon_int8_ue8m0_norm_f32g")]]
kernel void zipsr_muon_int8_ue8m0_norm_kernel<float>(
    device const float*, device const char*, device const uchar*, device char*,
    device uchar*, device ushort*, device float*, device const uint*, device const float*,
    device const uint*, uint2, uint);
template [[host_name("zipsr_muon_int8_ue8m0_norm_bf16g")]]
kernel void zipsr_muon_int8_ue8m0_norm_kernel<ushort>(
    device const ushort*, device const char*, device const uchar*, device char*,
    device uchar*, device ushort*, device float*, device const uint*, device const float*,
    device const uint*, uint2, uint);

// ============================================================================
// 3D SwitchLinear MoE Indexed In-Place Writeback (count_e==0 skips PE -> WD only)
// ============================================================================
template <typename OrthoT>
kernel void zipsr_muon_indexed_wb_kernel(
    device const ushort* p_3d_in    [[buffer(0)]],
    device const OrthoT* o_win      [[buffer(1)]],
    device const int* expert_slot   [[buffer(2)]],
    device ushort* p_3d_out         [[buffer(3)]],
    device const uint* dims         [[buffer(4)]],
    device const float* fparams     [[buffer(5)]],
    device const uint* uparams      [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    // dims: [E, mat_numel, total_numel]
    uint total = dims[2];
    if (gid >= total) {
        return;
    }
    uint mat_numel = dims[1];
    uint e = gid / mat_numel;
    uint local_id = gid - e * mat_numel;
    int slot = expert_slot[e];
    if (slot == -2) {
        if (static_cast<device const ushort*>(p_3d_out) != p_3d_in) {
            p_3d_out[gid] = p_3d_in[gid];
        }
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

    float p_f32 = bf16_u16_to_fp32(p_3d_in[gid]);
    float w_ideal = p_f32 * decay;
    if (slot >= 0) {
        ulong o_idx = ulong(slot) * ulong(mat_numel) + ulong(local_id);
        float o_f32 = load_grad_f32(o_win[o_idx]);
        float eff_decay = ((use_cwd != 0u) && !((p_f32 * o_f32) > 0.0f)) ? 1.0f : decay;
        float upd = (eff_lr == 0.0f) ? 0.0f : (eff_lr * o_f32);
        w_ideal = p_f32 * eff_decay - upd;
    }
    uint4 r = philox4x32_7(seed_lo, seed_hi, gid, 0u, step_lo, step_hi, n_rounds);
    p_3d_out[gid] = fp32_to_bf16_sr_u16(w_ideal, r.x & 0xFFFFu);
}

template [[host_name("zipsr_muon_indexed_wb_f32o")]]
kernel void zipsr_muon_indexed_wb_kernel<float>(
    device const ushort*, device const float*, device const int*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_indexed_wb_bf16o")]]
kernel void zipsr_muon_indexed_wb_kernel<ushort>(
    device const ushort*, device const ushort*, device const int*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);

// ============================================================================
// Upper-triangle mirrored 64x64 padded simdgroup_matrix<bfloat,8,8> bf16_syrk
// 1D upper-triangle grid (zero idle TGs), 8 SIMD groups (256 threads),
// coalesced loads for both tall=0 (X @ X^T) and tall=1 (X^T @ X),
// exact bitwise G[i,j] == G[j,i].
// ============================================================================
inline uint2 decode_upper_tile(uint idx, uint n_tiles) {
    // Solve r * n_tiles - r*(r-1)/2 <= idx for row r, then exact integer boundary adjust.
    float b = 2.0f * float(n_tiles) + 1.0f;
    float disc = max(b * b - 8.0f * float(idx), 0.0f);
    uint r = uint(max(0.0f, floor((b - sqrt(disc)) * 0.5f)));
    if (r >= n_tiles) {
        r = n_tiles - 1u;
    }
    while (r > 0u && (r * n_tiles - (r * (r - 1u)) / 2u) > idx) {
        --r;
    }
    while (r + 1u < n_tiles && ((r + 1u) * n_tiles - ((r + 1u) * r) / 2u) <= idx) {
        ++r;
    }
    uint row_start = r * n_tiles - (r * (r - 1u)) / 2u;
    uint c = r + (idx - row_start);
    return uint2(r, c);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void zipsr_bf16_syrk(
    device const bfloat* x_in   [[buffer(0)]],
    device bfloat* g_out        [[buffer(1)]],
    device const uint* dims     [[buffer(2)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    // dims: [B, M, N, tall]
    uint m_dim = dims[1];
    uint n_dim = dims[2];
    uint tall = dims[3];
    uint s_dim = (tall != 0u) ? n_dim : m_dim;
    uint k_dim = (tall != 0u) ? m_dim : n_dim;
    uint n_tiles = (s_dim + 63u) >> 6u;
    uint2 rc = decode_upper_tile(tgid.x, n_tiles);
    uint tile_r = rc.x;
    uint tile_c = rc.y;
    uint row0 = tile_r * 64u;
    uint col0 = tile_c * 64u;
    uint batch = tgid.z;
    if (row0 >= s_dim || col0 >= s_dim) {
        return;
    }

    uint sg_r = (sg_id >> 1u) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    uint tid = sg_id * 32u + lane;
    threadgroup bfloat tile_a[64][36];
    threadgroup bfloat tile_b[32][68];
    threadgroup float stage[8][8][8];
    ulong batch_x_off = ulong(batch) * ulong(m_dim) * ulong(n_dim);
    ulong batch_g_off = ulong(batch) * ulong(s_dim) * ulong(s_dim);

    simdgroup_matrix<float, 8, 8> acc[2][4];
    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint bj = 0u; bj < 4u; ++bj) {
            acc[bi][bj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += 32u) {
        if (tall != 0u) {
            // Coalesced along s_dim (n_dim): thread reads contiguous columns.
            for (uint e = tid; e < 2048u; e += 256u) {
                uint lk = e >> 6u;
                uint ls = e & 63u;
                uint gk = k0 + lk;
                bfloat va = bfloat(0.0f);
                bfloat vb = bfloat(0.0f);
                if (gk < k_dim) {
                    ulong base = batch_x_off + ulong(gk) * ulong(n_dim);
                    if (row0 + ls < s_dim) {
                        va = x_in[base + ulong(row0 + ls)];
                    }
                    if (col0 + ls < s_dim) {
                        vb = x_in[base + ulong(col0 + ls)];
                    }
                }
                tile_a[ls][lk] = va;
                tile_b[lk][ls] = vb;
            }
        } else {
            // Coalesced along k_dim (n_dim): thread reads contiguous columns.
            for (uint e = tid; e < 2048u; e += 256u) {
                uint ls = e >> 5u;
                uint lk = e & 31u;
                uint gk = k0 + lk;
                bfloat va = bfloat(0.0f);
                bfloat vb = bfloat(0.0f);
                if (gk < k_dim) {
                    if (row0 + ls < s_dim) {
                        va = x_in[batch_x_off + ulong(row0 + ls) * ulong(n_dim) + ulong(gk)];
                    }
                    if (col0 + ls < s_dim) {
                        vb = x_in[batch_x_off + ulong(col0 + ls) * ulong(n_dim) + ulong(gk)];
                    }
                }
                tile_a[ls][lk] = va;
                tile_b[lk][ls] = vb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &tile_a[sg_r][kk], 36);
            simdgroup_load(a1, &tile_a[sg_r + 8u][kk], 36);
            simdgroup_load(b0, &tile_b[kk][sg_c], 68);
            simdgroup_load(b1, &tile_b[kk][sg_c + 8u], 68);
            simdgroup_load(b2, &tile_b[kk][sg_c + 16u], 68);
            simdgroup_load(b3, &tile_b[kk][sg_c + 24u], 68);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_diag = (tile_r == tile_c);
    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint bj = 0u; bj < 4u; ++bj) {
            simdgroup_store(acc[bi][bj], &stage[sg_id][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint br = row0 + sg_r + bi * 8u;
            uint bc = col0 + sg_c + bj * 8u;
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint e = lane + pass * 32u;
                uint er = e >> 3u;
                uint ec = e & 7u;
                uint gr = br + er;
                uint gc = bc + ec;
                if (gr < s_dim && gc < s_dim) {
                    if (!is_diag || gc >= gr) {
                        bfloat v = bfloat(stage[sg_id][er][ec]);
                        g_out[batch_g_off + ulong(gr) * ulong(s_dim) + ulong(gc)] = v;
                        if (!is_diag || gc > gr) {
                            g_out[batch_g_off + ulong(gc) * ulong(s_dim) + ulong(gr)] = v;
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Non-donated fallback byte copy for Mode B lazy state buffers
// ============================================================================
kernel void zipsr_copy_u8(
    device const uchar* src [[buffer(0)]],
    device uchar* dst       [[buffer(1)]],
    uint gid                [[thread_position_in_grid]],
    uint nbytes             [[threads_per_grid]]
) {
    if (gid < nbytes) {
        dst[gid] = src[gid];
    }
}
