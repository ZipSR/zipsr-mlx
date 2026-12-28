// Copyright 2026 A2O Labs (Apache-2.0).
// Packed Muon K2/K4, sparse-tile K4v, 3D MoE indexed writeback, and u8 copy kernels.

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

// ============================================================================
// 3D SwitchLinear MoE Indexed In-Place Writeback (count_e==0 skips PE -> WD only)
// ============================================================================
template <typename OrthoT, bool Windowed = false>
kernel void zipsr_muon_indexed_wb_kernel(
    device const ushort* p_3d_in    [[buffer(0)]],
    device const OrthoT* o_win      [[buffer(1)]],
    device const int* expert_slot   [[buffer(2)]],
    device ushort* p_3d_out         [[buffer(3)]],
    device const uint* dims         [[buffer(4)]],
    device const float* fparams     [[buffer(5)]],
    device const uint* uparams      [[buffer(6)]],
    uint local_tid                  [[thread_position_in_grid]]
) {
    // dims: [E, mat_numel, total_numel] or [E, mat_numel, total_numel, win_start_e, win_count_e]
    uint mat_numel = dims[1];
    uint total = dims[2];
    uint gid = local_tid;
    if (Windowed) {
        uint win_start = dims[3];
        uint win_count = dims[4];
        if (local_tid >= win_count * mat_numel) {
            return;
        }
        gid = win_start * mat_numel + local_tid;
        if (gid >= (win_start + win_count) * mat_numel || gid >= total) {
            return;
        }
    } else if (gid >= total) {
        return;
    }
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
kernel void zipsr_muon_indexed_wb_kernel<float, false>(
    device const ushort*, device const float*, device const int*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_indexed_wb_bf16o")]]
kernel void zipsr_muon_indexed_wb_kernel<ushort, false>(
    device const ushort*, device const ushort*, device const int*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_indexed_wb_win_f32o")]]
kernel void zipsr_muon_indexed_wb_kernel<float, true>(
    device const ushort*, device const float*, device const int*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_indexed_wb_win_bf16o")]]
kernel void zipsr_muon_indexed_wb_kernel<ushort, true>(
    device const ushort*, device const ushort*, device const int*, device ushort*,
    device const uint*, device const float*, device const uint*, uint);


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


// ============================================================================
// 3D SwitchLinear MoE O(1) Lazy K2 & Lazy Indexed Writeback
// beta_eff_in is window-sliced float32[k_cur]; d_wd_catchup is full float32[E].
// ============================================================================
template <typename GradT>
kernel void zipsr_muon_int8_ue8m0_lazy_3d_kernel(
    device const GradT* g_in         [[buffer(0)]],
    device const char* mq_in         [[buffer(1)]],
    device const uchar* ms_in        [[buffer(2)]],
    device const float* beta_eff_in  [[buffer(3)]],
    device char* mq_out              [[buffer(4)]],
    device uchar* ms_out             [[buffer(5)]],
    device ushort* upd_bf16_out      [[buffer(6)]],
    device float* blk_sq_out         [[buffer(7)]],
    device const uint* dims          [[buffer(8)]],
    device const float* fparams      [[buffer(9)]],
    device const uint* uparams       [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint rows = dims[0];
    uint cols = dims[1];
    uint n_blk = dims[2];
    uint d_out = dims[3];
    uint k_cur = dims[4];
    uint r = tgid.y;
    uint bc = tgid.x;
    if (r >= rows || bc >= n_blk) {
        return;
    }
    uint is_first = uparams[0];
    uint c0 = bc * 128u + tid * 2u;
    uint c1 = c0 + 1u;
    bool valid0 = (c0 < cols);
    bool valid1 = (c1 < cols);
    ulong idx0 = ulong(r) * ulong(cols) + ulong(c0);
    ulong idx1 = idx0 + 1ul;
    ulong s_idx = ulong(r) * ulong(n_blk) + ulong(bc);
    uint e_loc = r / d_out;
    float b_eff = (e_loc < k_cur) ? beta_eff_in[e_loc] : -1.0f;

    // Sentinel skip for sleeping experts: always zero upd & blk_sq; copy mq/ms iff non-donated.
    if (b_eff < 0.0f) {
        if (valid0) {
            upd_bf16_out[idx0] = 0u;
            if (static_cast<device const char*>(mq_out) != mq_in) {
                mq_out[idx0] = (is_first == 0u) ? mq_in[idx0] : char(0);
            }
        }
        if (valid1) {
            upd_bf16_out[idx1] = 0u;
            if (static_cast<device const char*>(mq_out) != mq_in) {
                mq_out[idx1] = (is_first == 0u) ? mq_in[idx1] : char(0);
            }
        }
        if (tid == 0u) {
            blk_sq_out[s_idx] = 0.0f;
            if (static_cast<device const uchar*>(ms_out) != ms_in) {
                ms_out[s_idx] = (is_first == 0u) ? ms_in[s_idx] : uchar(127u);
            }
        }
        return;
    }

    float beta = fparams[0];
    float one_m_beta = fparams[1];
    uint nesterov = uparams[1];
    uint sg_id = tid >> 5u;
    uint lane = tid & 31u;

    uint g_bits0 = valid0 ? load_grad_f32_bits(g_in[idx0]) : 0u;
    uint g_bits1 = valid1 ? load_grad_f32_bits(g_in[idx1]) : 0u;
    uint g_abs0 = g_bits0 & 0x7FFFFFFFu;
    uint g_abs1 = g_bits1 & 0x7FFFFFFFu;
    float g_val0 = valid0 ? as_type<float>(g_bits0) : 0.0f;
    float g_val1 = valid1 ? as_type<float>(g_bits1) : 0.0f;
    bool has_prev = (is_first == 0u) && (b_eff > 0.0f);
    uint ms_prev_u = has_prev ? uint(ms_in[s_idx]) : 127u;
    int mq_prev0 = (has_prev && valid0) ? int(mq_in[idx0]) : 0;
    int mq_prev1 = (has_prev && valid1) ? int(mq_in[idx1]) : 0;

    bool direct_g = (beta == 0.0f);
    bool t_near_sub = (!direct_g) && (
        (valid0 && (((g_abs0 > 0u) && (g_abs0 < 0x0D800000u)) || (has_prev && (ms_prev_u < 60u)))) ||
        (valid1 && (((g_abs1 > 0u) && (g_abs1 < 0x0D800000u)) || (has_prev && (ms_prev_u < 60u))))
    );
    bool t_large = (!direct_g) && (
        (valid0 && ((g_abs0 >= 0x71800000u) || (has_prev && (ms_prev_u >= 227u)))) ||
        (valid1 && ((g_abs1 >= 0x71800000u) || (has_prev && (ms_prev_u >= 227u))))
    );
    uint sg_flags = simd_or((t_near_sub ? 1u : 0u) | (t_large ? 2u : 0u));
    threadgroup uint s_flags_u[2];
    if (lane == 0u) {
        s_flags_u[sg_id] = sg_flags;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint blk_flags = s_flags_u[0] | s_flags_u[1];
    bool use_shift24 = ((blk_flags & 1u) != 0u) && ((blk_flags & 2u) == 0u);

    float m_prev0 = (has_prev && valid0) ? muon_m_prev_decode(ms_prev_u, mq_prev0, use_shift24) : 0.0f;
    float m_prev1 = (has_prev && valid1) ? muon_m_prev_decode(ms_prev_u, mq_prev1, use_shift24) : 0.0f;
    float g_eff0 = (use_shift24 && valid0) ? f32_from_bits_scaled24(g_bits0) : g_val0;
    float g_eff1 = (use_shift24 && valid1) ? f32_from_bits_scaled24(g_bits1) : g_val1;
    float m_new0 = direct_g ? g_val0 : (b_eff * m_prev0 + one_m_beta * g_eff0);
    float m_new1 = direct_g ? g_val1 : (b_eff * m_prev1 + one_m_beta * g_eff1);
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

template [[host_name("zipsr_muon_int8_ue8m0_lazy_3d_f32g")]]
kernel void zipsr_muon_int8_ue8m0_lazy_3d_kernel<float>(
    device const float*, device const char*, device const uchar*, device const float*,
    device char*, device uchar*, device ushort*, device float*,
    device const uint*, device const float*, device const uint*, uint2, uint);
template [[host_name("zipsr_muon_int8_ue8m0_lazy_3d_bf16g")]]
kernel void zipsr_muon_int8_ue8m0_lazy_3d_kernel<ushort>(
    device const ushort*, device const char*, device const uchar*, device const float*,
    device char*, device uchar*, device ushort*, device float*,
    device const uint*, device const float*, device const uint*, uint2, uint);

template <typename OrthoT, bool Windowed = false>
kernel void zipsr_muon_indexed_wb_lazy_kernel(
    device const ushort* p_3d_in    [[buffer(0)]],
    device const OrthoT* o_win      [[buffer(1)]],
    device const int* expert_slot   [[buffer(2)]],
    device const float* d_wd_catch  [[buffer(3)]],
    device ushort* p_3d_out         [[buffer(4)]],
    device const uint* dims         [[buffer(5)]],
    device const float* fparams     [[buffer(6)]],
    device const uint* uparams      [[buffer(7)]],
    uint local_tid                  [[thread_position_in_grid]]
) {
    uint mat_numel = dims[1];
    uint total = dims[2];
    uint gid = local_tid;
    if (Windowed) {
        uint win_start = dims[3];
        uint win_count = dims[4];
        if (local_tid >= win_count * mat_numel) {
            return;
        }
        gid = win_start * mat_numel + local_tid;
        if (gid >= (win_start + win_count) * mat_numel || gid >= total) {
            return;
        }
    } else if (gid >= total) {
        return;
    }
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

    float p_awake = bf16_u16_to_fp32(p_3d_in[gid]) * d_wd_catch[e];
    float w_ideal = p_awake * decay;
    if (slot >= 0) {
        ulong o_idx = ulong(slot) * ulong(mat_numel) + ulong(local_id);
        float o_f32 = load_grad_f32(o_win[o_idx]);
        float eff_decay = ((use_cwd != 0u) && !((p_awake * o_f32) > 0.0f)) ? 1.0f : decay;
        float upd = (eff_lr == 0.0f) ? 0.0f : (eff_lr * o_f32);
        w_ideal = p_awake * eff_decay - upd;
    }
    uint4 r = philox4x32_7(seed_lo, seed_hi, gid, 0u, step_lo, step_hi, n_rounds);
    p_3d_out[gid] = fp32_to_bf16_sr_u16(w_ideal, r.x & 0xFFFFu);
}

template [[host_name("zipsr_muon_indexed_wb_lazy_f32o")]]
kernel void zipsr_muon_indexed_wb_lazy_kernel<float, false>(
    device const ushort*, device const float*, device const int*, device const float*,
    device ushort*, device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_indexed_wb_lazy_bf16o")]]
kernel void zipsr_muon_indexed_wb_lazy_kernel<ushort, false>(
    device const ushort*, device const ushort*, device const int*, device const float*,
    device ushort*, device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_indexed_wb_lazy_win_f32o")]]
kernel void zipsr_muon_indexed_wb_lazy_kernel<float, true>(
    device const ushort*, device const float*, device const int*, device const float*,
    device ushort*, device const uint*, device const float*, device const uint*, uint);
template [[host_name("zipsr_muon_indexed_wb_lazy_win_bf16o")]]
kernel void zipsr_muon_indexed_wb_lazy_kernel<ushort, true>(
    device const ushort*, device const ushort*, device const int*, device const float*,
    device ushort*, device const uint*, device const float*, device const uint*, uint);
