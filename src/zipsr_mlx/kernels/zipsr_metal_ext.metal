// Copyright 2026 A2O Labs (Apache-2.0).
// Companion Metal 3.1 translation unit: Muon norm-fused K2 and bf16_syrk.

#include <metal_simdgroup_matrix>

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

struct SyrkTiles {
    bfloat tile_a[64][36];
    bfloat tile_b[32][68];
};

union SyrkScratch {
    SyrkTiles tiles;
    float stage[8][8][8];
};

// Arm 1 (default M1-M5): union scratch overlapping {tile_a, tile_b} and stage (8.75 KiB TG, -18.6%).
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
    threadgroup SyrkScratch scratch;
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
                scratch.tiles.tile_a[ls][lk] = va;
                scratch.tiles.tile_b[lk][ls] = vb;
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
                scratch.tiles.tile_a[ls][lk] = va;
                scratch.tiles.tile_b[lk][ls] = vb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &scratch.tiles.tile_a[sg_r][kk], 36);
            simdgroup_load(a1, &scratch.tiles.tile_a[sg_r + 8u][kk], 36);
            simdgroup_load(b0, &scratch.tiles.tile_b[kk][sg_c], 68);
            simdgroup_load(b1, &scratch.tiles.tile_b[kk][sg_c + 8u], 68);
            simdgroup_load(b2, &scratch.tiles.tile_b[kk][sg_c + 16u], 68);
            simdgroup_load(b3, &scratch.tiles.tile_b[kk][sg_c + 24u], 68);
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
            simdgroup_store(acc[bi][bj], &scratch.stage[sg_id][0][0], 8);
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
                        bfloat v = bfloat(scratch.stage[sg_id][er][ec]);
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

// Arm 2 (M3+ architecture_gen >= 15, aligned s_dim % 64 == 0 && k_dim % 8 == 0 && s/k <= 4096):
// Direct L1 simdgroup_load, zero K-loop barriers, 2.00 KiB TG (-81.4%).
[[max_total_threads_per_threadgroup(256)]]
kernel void zipsr_bf16_syrk_direct_l1(
    device const bfloat* x_in   [[buffer(0)]],
    device bfloat* g_out        [[buffer(1)]],
    device const uint* dims     [[buffer(2)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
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
    threadgroup float stage[8][8][8];
    ulong batch_x_off = ulong(batch) * ulong(m_dim) * ulong(n_dim);
    ulong batch_g_off = ulong(batch) * ulong(s_dim) * ulong(s_dim);
    ulong stride = ulong(n_dim);

    simdgroup_matrix<float, 8, 8> acc[2][4];
    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint bj = 0u; bj < 4u; ++bj) {
            acc[bi][bj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint kk = 0u; kk < k_dim; kk += 8u) {
        simdgroup_matrix<bfloat, 8, 8> a0, a1, b0, b1, b2, b3;
        if (tall != 0u) {
            ulong base = batch_x_off + ulong(kk) * stride;
            simdgroup_load(a0, x_in + base + ulong(row0 + sg_r), stride, ulong2(0, 0), true);
            simdgroup_load(a1, x_in + base + ulong(row0 + sg_r + 8u), stride, ulong2(0, 0), true);
            simdgroup_load(b0, x_in + base + ulong(col0 + sg_c), stride, ulong2(0, 0), false);
            simdgroup_load(b1, x_in + base + ulong(col0 + sg_c + 8u), stride, ulong2(0, 0), false);
            simdgroup_load(b2, x_in + base + ulong(col0 + sg_c + 16u), stride, ulong2(0, 0), false);
            simdgroup_load(b3, x_in + base + ulong(col0 + sg_c + 24u), stride, ulong2(0, 0), false);
        } else {
            ulong base_r = batch_x_off + ulong(row0 + sg_r) * stride + ulong(kk);
            ulong base_c = batch_x_off + ulong(col0 + sg_c) * stride + ulong(kk);
            simdgroup_load(a0, x_in + base_r, stride, ulong2(0, 0), false);
            simdgroup_load(a1, x_in + base_r + 8ul * stride, stride, ulong2(0, 0), false);
            simdgroup_load(b0, x_in + base_c, stride, ulong2(0, 0), true);
            simdgroup_load(b1, x_in + base_c + 8ul * stride, stride, ulong2(0, 0), true);
            simdgroup_load(b2, x_in + base_c + 16ul * stride, stride, ulong2(0, 0), true);
            simdgroup_load(b3, x_in + base_c + 24ul * stride, stride, ulong2(0, 0), true);
        }
        simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
        simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
        simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
        simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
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

