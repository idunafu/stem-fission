# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Custom lossless Triton kernels for CUDA inference."""

import math

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TENSOR_DESCRIPTOR = True
except ImportError:
    _HAS_TENSOR_DESCRIPTOR = False


def can_use_triton(tensor: Tensor) -> bool:
    return HAS_TRITON and tensor.is_cuda


def can_use_tma(tensor: Tensor) -> bool:
    if not (HAS_TRITON and _HAS_TENSOR_DESCRIPTOR and tensor.is_cuda):
        return False
    return torch.cuda.get_device_capability(tensor.device)[0] >= 9


def can_use_triton_mm(x: Tensor, weight: Tensor) -> bool:
    if not (HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and weight.dtype == x.dtype):
        return False
    K = x.shape[-1]
    M = x.numel() // K
    N = weight.shape[0]
    return M >= 128 and M % 128 == 0 and N % 128 == 0 and K % 64 == 0


def can_use_row_complete_mm(x: Tensor, weight: Tensor) -> bool:
    if not (HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and weight.dtype == x.dtype):
        return False
    K = x.shape[-1]
    M = x.numel() // K
    D = weight.shape[0]
    return D in (128, 256, 512) and M >= 64 and M % 64 == 0 and K % 64 == 0


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_xm,
        stride_om,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = x * rstd * w
        tl.store(out_ptr + row * stride_om + offs, y, mask=mask)

    @triton.jit
    def _residual_rmsnorm_kernel(
        x_ptr,
        delta_ptr,
        w_ptr,
        sum_out_ptr,
        norm_out_ptr,
        stride_xm,
        stride_dm,
        stride_sm,
        stride_nm,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WRITE_SUM: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + row * stride_dm + offs, mask=mask, other=0.0).to(tl.float32)
        s = x + d
        if WRITE_SUM:
            tl.store(sum_out_ptr + row * stride_sm + offs, s, mask=mask)
        s = s.to(x_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(s * s, axis=0) / D
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = s * rstd * w
        tl.store(norm_out_ptr + row * stride_nm + offs, y, mask=mask)

    @triton.jit
    def _residual_rmsnorm_transpose_rmsnorm_kernel(
        x_ptr,
        delta_ptr,
        post_w_ptr,
        next_w_ptr,
        out_ptr,
        out_norm_ptr,
        N_DIM,
        F_DIM,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WRITE_NEXT_NORM: tl.constexpr,
    ):
        """Fuses: y = post_norm(x + delta), transpose [B, N, F, D] -> [B, F, N, D], and optional next_norm(y)."""
        pid = tl.program_id(0)
        f = pid % F_DIM
        bn = pid // F_DIM
        n = bn % N_DIM
        b = bn // N_DIM

        in_row = pid
        out_row = (b * F_DIM + f) * N_DIM + n

        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + in_row * D + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + in_row * D + offs, mask=mask, other=0.0).to(tl.float32)
        s = (x + d).to(x_ptr.dtype.element_ty).to(tl.float32)

        post_w = tl.load(post_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd1 = tl.math.rsqrt(tl.sum(s * s, axis=0) / D + EPS)
        y = (s * rstd1 * post_w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + out_row * D + offs, y, mask=mask)

        if WRITE_NEXT_NORM:
            yf = y.to(tl.float32)
            next_w = tl.load(next_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            rstd2 = tl.math.rsqrt(tl.sum(yf * yf, axis=0) / D + EPS)
            yn = (yf * rstd2 * next_w).to(out_norm_ptr.dtype.element_ty)
            tl.store(out_norm_ptr + out_row * D + offs, yn, mask=mask)

    @triton.jit
    def _residual_rmsnorm_add_adapter_transpose_kernel(
        x_ptr,
        delta_ptr,
        post_w_ptr,
        adapter_ptr,
        next_w_ptr,
        out_ptr,
        out_norm_ptr,
        F_DIM,
        N_DIM,
        ADAPTER_F,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DO_TRANSPOSE: tl.constexpr,
        WRITE_NEXT_NORM: tl.constexpr,
    ):
        """Fuses: y = post_norm(x + delta) + adapter[b, f, 0, :], optional transpose [B, F, N, D] -> [B, N, F, D], and optional next_norm(y)."""
        pid = tl.program_id(0)
        n = pid % N_DIM
        bf = pid // N_DIM
        f = bf % F_DIM
        b = bf // F_DIM

        in_row = pid
        if DO_TRANSPOSE:
            out_row = (b * N_DIM + n) * F_DIM + f
        else:
            out_row = in_row

        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + in_row * D + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + in_row * D + offs, mask=mask, other=0.0).to(tl.float32)
        s = (x + d).to(x_ptr.dtype.element_ty).to(tl.float32)

        post_w = tl.load(post_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd1 = tl.math.rsqrt(tl.sum(s * s, axis=0) / D + EPS)
        y_norm = (s * rstd1 * post_w).to(out_ptr.dtype.element_ty)

        if f < ADAPTER_F:
            ad_row = b * ADAPTER_F + f
            ad = tl.load(adapter_ptr + ad_row * D + offs, mask=mask, other=0.0).to(tl.float32)
            y = (y_norm.to(tl.float32) + ad).to(out_ptr.dtype.element_ty)
        else:
            y = y_norm

        tl.store(out_ptr + out_row * D + offs, y, mask=mask)

        if WRITE_NEXT_NORM:
            yf = y.to(tl.float32)
            next_w = tl.load(next_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            rstd2 = tl.math.rsqrt(tl.sum(yf * yf, axis=0) / D + EPS)
            yn = (yf * rstd2 * next_w).to(out_norm_ptr.dtype.element_ty)
            tl.store(out_norm_ptr + out_row * D + offs, yn, mask=mask)

    @triton.jit
    def _qkv_rope_split_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        S,
        stride_qkv_b,
        stride_qkv_s,
        stride_out_b,
        stride_out_h,
        stride_out_s,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Splits qkv [B, S, 3*H*D] into contiguous q, k, v [B, H, S, D] and applies fp32 RoPE to q and k."""
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        offs_d = tl.arange(0, HEAD_DIM)
        offs_half = tl.arange(0, HALF_DIM)

        cs_offs = offs_s[:, None] * HALF_DIM + offs_half[None, :]
        cos = tl.load(cos_ptr + cs_offs, mask=mask_s[:, None], other=1.0)
        sin = tl.load(sin_ptr + cs_offs, mask=mask_s[:, None], other=0.0)

        base_in = pid_b * stride_qkv_b + offs_s[:, None] * stride_qkv_s
        hd = H * HEAD_DIM
        q_in_offs = base_in + (pid_h * HEAD_DIM + offs_d[None, :])
        k_in_offs = base_in + (hd + pid_h * HEAD_DIM + offs_d[None, :])
        v_in_offs = base_in + (2 * hd + pid_h * HEAD_DIM + offs_d[None, :])

        out_offs = pid_b * stride_out_b + pid_h * stride_out_h + offs_s[:, None] * stride_out_s + offs_d[None, :]

        q_raw = tl.load(qkv_ptr + q_in_offs, mask=mask_s[:, None], other=0.0).to(tl.float32)
        q0, q1 = tl.split(tl.reshape(q_raw, (BLOCK_S, HALF_DIM, 2)))
        q_out = tl.reshape(tl.join(q0 * cos - q1 * sin, q0 * sin + q1 * cos), (BLOCK_S, HEAD_DIM)).to(
            q_ptr.dtype.element_ty
        )
        tl.store(q_ptr + out_offs, q_out, mask=mask_s[:, None])

        k_raw = tl.load(qkv_ptr + k_in_offs, mask=mask_s[:, None], other=0.0).to(tl.float32)
        k0, k1 = tl.split(tl.reshape(k_raw, (BLOCK_S, HALF_DIM, 2)))
        k_out = tl.reshape(tl.join(k0 * cos - k1 * sin, k0 * sin + k1 * cos), (BLOCK_S, HEAD_DIM)).to(
            k_ptr.dtype.element_ty
        )
        tl.store(k_ptr + out_offs, k_out, mask=mask_s[:, None])

        v_raw = tl.load(qkv_ptr + v_in_offs, mask=mask_s[:, None], other=0.0)
        tl.store(v_ptr + out_offs, v_raw, mask=mask_s[:, None])

    @triton.jit
    def _gated_attn_out_kernel(
        att_ptr,
        gate_ptr,
        v_ptr,
        vgain_ptr,
        out_ptr,
        S,
        stride_att_b,
        stride_att_h,
        stride_att_s,
        stride_gate_b,
        stride_gate_s,
        stride_out_b,
        stride_out_s,
        HEAD_DIM: tl.constexpr,
        BLOCK_S: tl.constexpr,
        HAS_VALUE_GAIN: tl.constexpr,
    ):
        """Fuses: (attended + value_gain * v).transpose(1, 2) * sigmoid(gate).unsqueeze(-1) -> [B, S, H*D]."""
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        offs_d = tl.arange(0, HEAD_DIM)

        att_offs = pid_b * stride_att_b + pid_h * stride_att_h + offs_s[:, None] * stride_att_s + offs_d[None, :]
        a = tl.load(att_ptr + att_offs, mask=mask_s[:, None], other=0.0).to(tl.float32)

        if HAS_VALUE_GAIN:
            v = tl.load(v_ptr + att_offs, mask=mask_s[:, None], other=0.0).to(tl.float32)
            vg = tl.load(vgain_ptr + pid_h).to(tl.float32)
            a = (a + vg * v).to(att_ptr.dtype.element_ty).to(tl.float32)

        g_offs = pid_b * stride_gate_b + offs_s * stride_gate_s + pid_h
        g_raw = tl.load(gate_ptr + g_offs, mask=mask_s, other=0.0).to(tl.float32)
        g = tl.sigmoid(g_raw).to(att_ptr.dtype.element_ty).to(tl.float32)

        y = (a * g[:, None]).to(out_ptr.dtype.element_ty)
        out_offs = pid_b * stride_out_b + offs_s[:, None] * stride_out_s + (pid_h * HEAD_DIM + offs_d[None, :])
        tl.store(out_ptr + out_offs, y, mask=mask_s[:, None])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8),
        ],
        key=["M", "K", "H"],
    )
    @triton.jit
    def _qkv_gate_linear_rope_split_kernel(
        x_ptr,
        w_ptr,
        gw_ptr,
        gb_ptr,
        cos_ptr,
        sin_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        gate_ptr,
        M,
        S,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_gwn,
        stride_gwk,
        stride_ob,
        stride_oh,
        stride_os,
        stride_gm,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        GATE_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused 2-head (BLOCK_N=128) QKV GEMM + fp32 RoPE + Split + L2-hot Gate GEMM."""
        pid = tl.program_id(0)
        num_pid_m = M // BLOCK_M
        n_qkv_tiles = (3 * H) // 2
        num_pid_n = n_qkv_tiles + 1
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk

        if pid_n == n_qkv_tiles:
            offs_g = tl.arange(0, GATE_N)
            mask_g = offs_g < H
            gw_ptrs = gw_ptr + offs_k[:, None] * stride_gwk + offs_g[None, :] * stride_gwn
            g_acc = tl.zeros((BLOCK_M, GATE_N), dtype=tl.float32)
            for _ in range(0, K // BLOCK_K):
                a = tl.load(x_ptrs)
                b = tl.load(gw_ptrs, mask=mask_g[None, :], other=0.0)
                g_acc = tl.dot(a, b, g_acc)
                x_ptrs += BLOCK_K * stride_xk
                gw_ptrs += BLOCK_K * stride_gwk
            gb = tl.load(gb_ptr + offs_g, mask=mask_g, other=0.0).to(tl.float32)
            g_out = (g_acc + gb[None, :]).to(gate_ptr.dtype.element_ty)
            tl.store(gate_ptr + offs_m[:, None] * stride_gm + offs_g[None, :], g_out, mask=mask_g[None, :])
            return

        BLOCK_N: tl.constexpr = 2 * HEAD_DIM
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

        b_idx = offs_m // S
        s_idx = offs_m % S
        offs_d = tl.arange(0, HEAD_DIM)
        offs_h2 = tl.arange(0, 2)

        half_tiles: tl.constexpr = H // 2
        if pid_n < 2 * half_tiles:
            offs_half = tl.arange(0, HALF_DIM)
            cs_offs = s_idx[:, None] * HALF_DIM + offs_half[None, :]
            cos = tl.load(cos_ptr + cs_offs)[:, None, :]
            sin = tl.load(sin_ptr + cs_offs)[:, None, :]
            a0, a1 = tl.split(tl.reshape(acc, (BLOCK_M, 2, HALF_DIM, 2)))
            acc3d = tl.reshape(tl.join(a0 * cos - a1 * sin, a0 * sin + a1 * cos), (BLOCK_M, 2, HEAD_DIM))
        else:
            acc3d = tl.reshape(acc, (BLOCK_M, 2, HEAD_DIM))

        out = acc3d.to(q_ptr.dtype.element_ty)

        if pid_n < half_tiles:
            h0 = pid_n * 2
            out_ptrs = (
                q_ptr
                + b_idx[:, None, None] * stride_ob
                + (h0 + offs_h2[None, :, None]) * stride_oh
                + s_idx[:, None, None] * stride_os
                + offs_d[None, None, :]
            )
            tl.store(out_ptrs, out)
        elif pid_n < 2 * half_tiles:
            h0 = (pid_n - half_tiles) * 2
            out_ptrs = (
                k_ptr
                + b_idx[:, None, None] * stride_ob
                + (h0 + offs_h2[None, :, None]) * stride_oh
                + s_idx[:, None, None] * stride_os
                + offs_d[None, None, :]
            )
            tl.store(out_ptrs, out)
        else:
            h0 = (pid_n - 2 * half_tiles) * 2
            out_ptrs = (
                v_ptr
                + b_idx[:, None, None] * stride_ob
                + (h0 + offs_h2[None, :, None]) * stride_oh
                + s_idx[:, None, None] * stride_os
                + offs_d[None, None, :]
            )
            tl.store(out_ptrs, out)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        ],
        key=["M", "K", "H"],
    )
    @triton.jit
    def _qkv_linear_rope_split_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        M,
        S,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_ob,
        stride_oh,
        stride_os,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused QKV GEMM + fp32 RoPE + Split directly to contiguous Q, K, V [B, H, S, HEAD_DIM]."""
        pid = tl.program_id(0)
        num_pid_m = M // BLOCK_M
        num_pid_n = 3 * H
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * HEAD_DIM + tl.arange(0, HEAD_DIM), HEAD_DIM), HEAD_DIM)
        offs_k = tl.arange(0, BLOCK_K)

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

        b_idx = offs_m // S
        s_idx = offs_m % S
        offs_d = tl.arange(0, HEAD_DIM)

        if pid_n < 2 * H:
            offs_half = tl.arange(0, HALF_DIM)
            cs_offs = s_idx[:, None] * HALF_DIM + offs_half[None, :]
            cos = tl.load(cos_ptr + cs_offs)
            sin = tl.load(sin_ptr + cs_offs)
            a0, a1 = tl.split(tl.reshape(acc, (BLOCK_M, HALF_DIM, 2)))
            acc = tl.reshape(tl.join(a0 * cos - a1 * sin, a0 * sin + a1 * cos), (BLOCK_M, HEAD_DIM))

        out = acc.to(q_ptr.dtype.element_ty)

        if pid_n < H:
            h = pid_n
            out_ptrs = q_ptr + b_idx[:, None] * stride_ob + h * stride_oh + s_idx[:, None] * stride_os + offs_d[None, :]
            tl.store(out_ptrs, out)
        elif pid_n < 2 * H:
            h = pid_n - H
            out_ptrs = k_ptr + b_idx[:, None] * stride_ob + h * stride_oh + s_idx[:, None] * stride_os + offs_d[None, :]
            tl.store(out_ptrs, out)
        else:
            h = pid_n - 2 * H
            out_ptrs = v_ptr + b_idx[:, None] * stride_ob + h * stride_oh + s_idx[:, None] * stride_os + offs_d[None, :]
            tl.store(out_ptrs, out)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _linear_add_kernel(
        x_ptr,
        w_ptr,
        res_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_rm,
        stride_rn,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused BF16/FP16 GEMM + Residual Add (no bias): out = x @ w.T + res."""
        pid = tl.program_id(0)
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

        res = tl.load(res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :] * stride_rn).to(tl.float32)
        out = (acc + res).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, out)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _linear_gelu_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused BF16/FP16 GEMM + Bias + exact GELU epilogue (requires M%128==0, N%128==0, K%64==0)."""
        pid = tl.program_id(0)
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

        bias = tl.load(b_ptr + offs_n).to(tl.float32)
        acc = acc + bias[None, :]
        # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        gelu = 0.5 * acc * (1.0 + tl.math.erf(acc * 0.7071067811865476))
        out = gelu.to(out_ptr.dtype.element_ty)

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, out)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 32, "BLOCK_K": 64}, num_stages=3, num_warps=8),
        ],
        key=["M", "K", "D"],
    )
    @triton.jit
    def _row_complete_linear_add_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        res_ptr,
        nw_ptr,
        sum_out_ptr,
        norm_out_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_rm,
        stride_sm,
        stride_nm,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Row-complete GEMM (BLOCK_N=D) + Residual Add + RMSNorm."""
        pid_m = tl.program_id(0)
        offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        offs_n = tl.arange(0, D)
        offs_k = tl.arange(0, BLOCK_K)

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

        res = tl.load(res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :]).to(tl.float32)
        s = (acc + res).to(sum_out_ptr.dtype.element_ty)
        tl.store(sum_out_ptr + offs_m[:, None] * stride_sm + offs_n[None, :], s)

        sf = s.to(tl.float32)
        nw = tl.load(nw_ptr + offs_n).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(sf * sf, axis=1) / D + EPS)
        yn = (sf * rstd[:, None] * nw[None, :]).to(norm_out_ptr.dtype.element_ty)
        tl.store(norm_out_ptr + offs_m[:, None] * stride_nm + offs_n[None, :], yn)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 32, "BLOCK_K": 64}, num_stages=3, num_warps=8),
        ],
        key=["M", "K", "D"],
    )
    @triton.jit
    def _row_complete_ffn_out_transpose_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        res_ptr,
        post_w_ptr,
        next_w_ptr,
        out_ptr,
        out_norm_ptr,
        M,
        K,
        N_DIM,
        F_DIM,
        stride_hm,
        stride_hk,
        stride_wn,
        stride_wk,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        WRITE_NEXT_NORM: tl.constexpr,
    ):
        """Row-complete FFN Out GEMM + Bias + Residual + PostNorm + Transpose [B,N,F,D]->[B,F,N,D] + optional NextNorm."""
        pid_m = tl.program_id(0)
        offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        offs_n = tl.arange(0, D)
        offs_k = tl.arange(0, BLOCK_K)

        h_ptrs = h_ptr + offs_m[:, None] * stride_hm + offs_k[None, :] * stride_hk
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(h_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            h_ptrs += BLOCK_K * stride_hk
            w_ptrs += BLOCK_K * stride_wk

        bias = tl.load(b_ptr + offs_n).to(tl.float32)
        res = tl.load(res_ptr + offs_m[:, None] * D + offs_n[None, :]).to(tl.float32)
        s = (acc + bias[None, :] + res).to(out_ptr.dtype.element_ty).to(tl.float32)

        post_w = tl.load(post_w_ptr + offs_n).to(tl.float32)
        rstd1 = tl.math.rsqrt(tl.sum(s * s, axis=1) / D + EPS)
        y = (s * rstd1[:, None] * post_w[None, :]).to(out_ptr.dtype.element_ty)

        f = offs_m % F_DIM
        bn = offs_m // F_DIM
        n = bn % N_DIM
        b_idx = bn // N_DIM
        out_row = (b_idx * F_DIM + f) * N_DIM + n

        tl.store(out_ptr + out_row[:, None] * D + offs_n[None, :], y)

        if WRITE_NEXT_NORM:
            yf = y.to(tl.float32)
            next_w = tl.load(next_w_ptr + offs_n).to(tl.float32)
            rstd2 = tl.math.rsqrt(tl.sum(yf * yf, axis=1) / D + EPS)
            yn = (yf * rstd2[:, None] * next_w[None, :]).to(out_norm_ptr.dtype.element_ty)
            tl.store(out_norm_ptr + out_row[:, None] * D + offs_n[None, :], yn)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 32, "BLOCK_K": 64}, num_stages=3, num_warps=8),
        ],
        key=["M", "K", "D"],
    )
    @triton.jit
    def _row_complete_ffn_out_add_adapter_transpose_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        res_ptr,
        post_w_ptr,
        adapter_ptr,
        next_w_ptr,
        out_ptr,
        out_norm_ptr,
        M,
        K,
        F_DIM,
        N_DIM,
        ADAPTER_F,
        stride_hm,
        stride_hk,
        stride_wn,
        stride_wk,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DO_TRANSPOSE: tl.constexpr,
        WRITE_NEXT_NORM: tl.constexpr,
    ):
        """Row-complete FFN Out GEMM + Bias + Residual + PostNorm + Adapter + optional Transpose + optional NextNorm."""
        pid_m = tl.program_id(0)
        offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        offs_n = tl.arange(0, D)
        offs_k = tl.arange(0, BLOCK_K)

        h_ptrs = h_ptr + offs_m[:, None] * stride_hm + offs_k[None, :] * stride_hk
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(h_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            h_ptrs += BLOCK_K * stride_hk
            w_ptrs += BLOCK_K * stride_wk

        bias = tl.load(b_ptr + offs_n).to(tl.float32)
        res = tl.load(res_ptr + offs_m[:, None] * D + offs_n[None, :]).to(tl.float32)
        s = (acc + bias[None, :] + res).to(out_ptr.dtype.element_ty).to(tl.float32)

        post_w = tl.load(post_w_ptr + offs_n).to(tl.float32)
        rstd1 = tl.math.rsqrt(tl.sum(s * s, axis=1) / D + EPS)
        y_norm = (s * rstd1[:, None] * post_w[None, :]).to(out_ptr.dtype.element_ty)

        n = offs_m % N_DIM
        bf = offs_m // N_DIM
        f = bf % F_DIM
        b_idx = bf // F_DIM

        mask_ad = f < ADAPTER_F
        ad_row = b_idx * ADAPTER_F + f
        ad = tl.load(adapter_ptr + ad_row[:, None] * D + offs_n[None, :], mask=mask_ad[:, None], other=0.0).to(
            tl.float32
        )
        y = (y_norm.to(tl.float32) + ad).to(out_ptr.dtype.element_ty)

        if DO_TRANSPOSE:
            out_row = (b_idx * N_DIM + n) * F_DIM + f
        else:
            out_row = offs_m

        tl.store(out_ptr + out_row[:, None] * D + offs_n[None, :], y)

        if WRITE_NEXT_NORM:
            yf = y.to(tl.float32)
            next_w = tl.load(next_w_ptr + offs_n).to(tl.float32)
            rstd2 = tl.math.rsqrt(tl.sum(yf * yf, axis=1) / D + EPS)
            yn = (yf * rstd2[:, None] * next_w[None, :]).to(out_norm_ptr.dtype.element_ty)
            tl.store(out_norm_ptr + out_row[:, None] * D + offs_n[None, :], yn)

    def _tma_mm_pre_hook(nargs):
        nargs["x_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["w_desc"].block_shape = [nargs["BLOCK_N"], nargs["BLOCK_K"]]
        nargs["out_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_N"]]

    def _tma_qkv_pre_hook(nargs):
        nargs["x_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["w_desc"].block_shape = [2 * nargs["HEAD_DIM"], nargs["BLOCK_K"]]

    def _tma_rc_pre_hook(nargs):
        nargs["x_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["w_desc"].block_shape = [nargs["D"], nargs["BLOCK_K"]]

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4, pre_hook=_tma_mm_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4, pre_hook=_tma_mm_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8, pre_hook=_tma_mm_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8, pre_hook=_tma_mm_pre_hook),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _tma_linear_gelu_kernel(
        x_desc,
        w_desc,
        b_ptr,
        out_desc,
        M,
        N,
        K,
        OUT_DTYPE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Blackwell/Hopper TMA GEMM + Bias + exact erf GELU."""
        pid = tl.program_id(0)
        num_pid_m = M // BLOCK_M
        num_pid_n = N // BLOCK_N
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = x_desc.load([m0, k])
            b = w_desc.load([n0, k])
            acc = tl.dot(a, b.T, acc)

        bias = tl.load(b_ptr + n0 + tl.arange(0, BLOCK_N)).to(tl.float32)
        acc = acc + bias[None, :]
        gelu = 0.5 * acc * (1.0 + tl.math.erf(acc * 0.7071067811865476))
        out_desc.store([m0, n0], gelu.to(OUT_DTYPE))

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4, pre_hook=_tma_qkv_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4, pre_hook=_tma_qkv_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8, pre_hook=_tma_qkv_pre_hook),
        ],
        key=["M", "K", "H"],
    )
    @triton.jit
    def _tma_qkv_gate_linear_rope_split_kernel(
        x_desc,
        w_desc,
        gw_ptr,
        gb_ptr,
        cos_ptr,
        sin_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        gate_ptr,
        M,
        S,
        K,
        stride_gwn,
        stride_gwk,
        stride_ob,
        stride_oh,
        stride_os,
        stride_gm,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        GATE_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Blackwell/Hopper TMA 2-head QKV GEMM + fp32 RoPE + Split + L2-hot Gate GEMM."""
        pid = tl.program_id(0)
        num_pid_m = M // BLOCK_M
        n_qkv_tiles = (3 * H) // 2
        num_pid_n = n_qkv_tiles + 1
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)

        if pid_n == n_qkv_tiles:
            offs_g = tl.arange(0, GATE_N)
            mask_g = offs_g < H
            offs_k = tl.arange(0, BLOCK_K)
            gw_ptrs = gw_ptr + offs_k[:, None] * stride_gwk + offs_g[None, :] * stride_gwn
            g_acc = tl.zeros((BLOCK_M, GATE_N), dtype=tl.float32)
            for k in range(0, K, BLOCK_K):
                a = x_desc.load([m0, k])
                b = tl.load(gw_ptrs, mask=mask_g[None, :], other=0.0)
                g_acc = tl.dot(a, b, g_acc)
                gw_ptrs += BLOCK_K * stride_gwk
            gb = tl.load(gb_ptr + offs_g, mask=mask_g, other=0.0).to(tl.float32)
            tl.store(
                gate_ptr + offs_m[:, None] * stride_gm + offs_g[None, :],
                (g_acc + gb[None, :]).to(gate_ptr.dtype.element_ty),
                mask=mask_g[None, :],
            )
            return

        BLOCK_N: tl.constexpr = 2 * HEAD_DIM
        n0 = pid_n * BLOCK_N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = x_desc.load([m0, k])
            b = w_desc.load([n0, k])
            acc = tl.dot(a, b.T, acc)

        b_idx = offs_m // S
        s_idx = offs_m % S
        offs_d = tl.arange(0, HEAD_DIM)
        offs_h2 = tl.arange(0, 2)
        half_tiles: tl.constexpr = H // 2

        if pid_n < 2 * half_tiles:
            offs_half = tl.arange(0, HALF_DIM)
            cs_offs = s_idx[:, None] * HALF_DIM + offs_half[None, :]
            cos = tl.load(cos_ptr + cs_offs)[:, None, :]
            sin = tl.load(sin_ptr + cs_offs)[:, None, :]
            a0, a1 = tl.split(tl.reshape(acc, (BLOCK_M, 2, HALF_DIM, 2)))
            acc3d = tl.reshape(tl.join(a0 * cos - a1 * sin, a0 * sin + a1 * cos), (BLOCK_M, 2, HEAD_DIM))
        else:
            acc3d = tl.reshape(acc, (BLOCK_M, 2, HEAD_DIM))

        out = acc3d.to(q_ptr.dtype.element_ty)
        if pid_n < half_tiles:
            h0 = pid_n * 2
            tl.store(
                q_ptr
                + b_idx[:, None, None] * stride_ob
                + (h0 + offs_h2[None, :, None]) * stride_oh
                + s_idx[:, None, None] * stride_os
                + offs_d[None, None, :],
                out,
            )
        elif pid_n < 2 * half_tiles:
            h0 = (pid_n - half_tiles) * 2
            tl.store(
                k_ptr
                + b_idx[:, None, None] * stride_ob
                + (h0 + offs_h2[None, :, None]) * stride_oh
                + s_idx[:, None, None] * stride_os
                + offs_d[None, None, :],
                out,
            )
        else:
            h0 = (pid_n - 2 * half_tiles) * 2
            tl.store(
                v_ptr
                + b_idx[:, None, None] * stride_ob
                + (h0 + offs_h2[None, :, None]) * stride_oh
                + s_idx[:, None, None] * stride_os
                + offs_d[None, None, :],
                out,
            )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_stages=3, num_warps=8, pre_hook=_tma_rc_pre_hook),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8, pre_hook=_tma_rc_pre_hook),
        ],
        key=["M", "K", "D"],
    )
    @triton.jit
    def _tma_rc_linear_add_rmsnorm_kernel(
        x_desc,
        w_desc,
        res_ptr,
        nw_ptr,
        sum_out_ptr,
        norm_out_ptr,
        M,
        K,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Blackwell/Hopper TMA Row-complete GEMM + Residual Add + RMSNorm."""
        pid_m = tl.program_id(0)
        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, D)

        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = x_desc.load([m0, k])
            b = w_desc.load([0, k])
            acc = tl.dot(a, b.T, acc)

        res = tl.load(res_ptr + offs_m[:, None] * D + offs_n[None, :]).to(tl.float32)
        s = (acc + res).to(sum_out_ptr.dtype.element_ty)
        tl.store(sum_out_ptr + offs_m[:, None] * D + offs_n[None, :], s)

        sf = s.to(tl.float32)
        nw = tl.load(nw_ptr + offs_n).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(sf * sf, axis=1) / D + EPS)
        yn = (sf * rstd[:, None] * nw[None, :]).to(norm_out_ptr.dtype.element_ty)
        tl.store(norm_out_ptr + offs_m[:, None] * D + offs_n[None, :], yn)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_stages=3, num_warps=8, pre_hook=_tma_rc_pre_hook),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8, pre_hook=_tma_rc_pre_hook),
        ],
        key=["M", "K", "D"],
    )
    @triton.jit
    def _tma_rc_ffn_out_transpose_kernel(
        x_desc,
        w_desc,
        b_ptr,
        res_ptr,
        post_w_ptr,
        next_w_ptr,
        out_ptr,
        out_norm_ptr,
        M,
        K,
        N_DIM,
        F_DIM,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        WRITE_NEXT_NORM: tl.constexpr,
    ):
        """Blackwell/Hopper TMA Row-complete FFN Out GEMM + Bias + Res + PostNorm + Transpose + optional NextNorm."""
        pid_m = tl.program_id(0)
        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, D)

        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = x_desc.load([m0, k])
            b = w_desc.load([0, k])
            acc = tl.dot(a, b.T, acc)

        bias = tl.load(b_ptr + offs_n).to(tl.float32)
        res = tl.load(res_ptr + offs_m[:, None] * D + offs_n[None, :]).to(tl.float32)
        s = (acc + bias[None, :] + res).to(out_ptr.dtype.element_ty).to(tl.float32)

        post_w = tl.load(post_w_ptr + offs_n).to(tl.float32)
        rstd1 = tl.math.rsqrt(tl.sum(s * s, axis=1) / D + EPS)
        y = (s * rstd1[:, None] * post_w[None, :]).to(out_ptr.dtype.element_ty)

        f = offs_m % F_DIM
        bn = offs_m // F_DIM
        n = bn % N_DIM
        b_idx = bn // N_DIM
        out_row = (b_idx * F_DIM + f) * N_DIM + n

        tl.store(out_ptr + out_row[:, None] * D + offs_n[None, :], y)

        if WRITE_NEXT_NORM:
            yf = y.to(tl.float32)
            next_w = tl.load(next_w_ptr + offs_n).to(tl.float32)
            rstd2 = tl.math.rsqrt(tl.sum(yf * yf, axis=1) / D + EPS)
            yn = (yf * rstd2[:, None] * next_w[None, :]).to(out_norm_ptr.dtype.element_ty)
            tl.store(out_norm_ptr + out_row[:, None] * D + offs_n[None, :], yn)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_stages=3, num_warps=8, pre_hook=_tma_rc_pre_hook),
            triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=3, num_warps=8, pre_hook=_tma_rc_pre_hook),
        ],
        key=["M", "K", "D"],
    )
    @triton.jit
    def _tma_rc_ffn_out_add_adapter_transpose_kernel(
        x_desc,
        w_desc,
        b_ptr,
        res_ptr,
        post_w_ptr,
        adapter_ptr,
        next_w_ptr,
        out_ptr,
        out_norm_ptr,
        M,
        K,
        F_DIM,
        N_DIM,
        ADAPTER_F,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DO_TRANSPOSE: tl.constexpr,
        WRITE_NEXT_NORM: tl.constexpr,
    ):
        """Blackwell/Hopper TMA Row-complete FFN Out GEMM + Bias + Res + PostNorm + Adapter + Transpose + NextNorm."""
        pid_m = tl.program_id(0)
        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, D)

        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = x_desc.load([m0, k])
            b = w_desc.load([0, k])
            acc = tl.dot(a, b.T, acc)

        bias = tl.load(b_ptr + offs_n).to(tl.float32)
        res = tl.load(res_ptr + offs_m[:, None] * D + offs_n[None, :]).to(tl.float32)
        s = (acc + bias[None, :] + res).to(out_ptr.dtype.element_ty).to(tl.float32)

        post_w = tl.load(post_w_ptr + offs_n).to(tl.float32)
        rstd1 = tl.math.rsqrt(tl.sum(s * s, axis=1) / D + EPS)
        y_norm = (s * rstd1[:, None] * post_w[None, :]).to(out_ptr.dtype.element_ty)

        n = offs_m % N_DIM
        bf = offs_m // N_DIM
        f = bf % F_DIM
        b_idx = bf // F_DIM

        mask_ad = f < ADAPTER_F
        ad_row = b_idx * ADAPTER_F + f
        ad = tl.load(adapter_ptr + ad_row[:, None] * D + offs_n[None, :], mask=mask_ad[:, None], other=0.0).to(
            tl.float32
        )
        y = (y_norm.to(tl.float32) + ad).to(out_ptr.dtype.element_ty)

        if DO_TRANSPOSE:
            out_row = (b_idx * N_DIM + n) * F_DIM + f
        else:
            out_row = offs_m

        tl.store(out_ptr + out_row[:, None] * D + offs_n[None, :], y)

        if WRITE_NEXT_NORM:
            yf = y.to(tl.float32)
            next_w = tl.load(next_w_ptr + offs_n).to(tl.float32)
            rstd2 = tl.math.rsqrt(tl.sum(yf * yf, axis=1) / D + EPS)
            yn = (yf * rstd2[:, None] * next_w[None, :]).to(out_norm_ptr.dtype.element_ty)
            tl.store(out_norm_ptr + out_row[:, None] * D + offs_n[None, :], yn)

    def _tma_fa_pre_hook(nargs):
        nargs["q_desc"].block_shape = [1, 1, nargs["BLOCK_M"], nargs["HEAD_DIM"]]
        nargs["k_desc"].block_shape = [1, 1, nargs["BLOCK_N"], nargs["HEAD_DIM"]]
        nargs["v_desc"].block_shape = [1, 1, nargs["BLOCK_N"], nargs["HEAD_DIM"]]

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=3, num_warps=4, pre_hook=_tma_fa_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=3, num_warps=4, pre_hook=_tma_fa_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=2, num_warps=4, pre_hook=_tma_fa_pre_hook),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=3, num_warps=8, pre_hook=_tma_fa_pre_hook),
        ],
        key=["S", "HAS_VALUE_GAIN", "HAS_BIAS"],
    )
    @triton.jit
    def _tma_flash_attn_gated_out_kernel(
        q_desc,
        k_desc,
        v_desc,
        v_ptr,
        gate_ptr,
        vgain_ptr,
        bias_ptr,
        out_ptr,
        S,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_gb,
        stride_gs,
        stride_bh,
        stride_bq,
        stride_ob,
        stride_os,
        HEAD_DIM: tl.constexpr,
        SM_SCALE_LOG2: tl.constexpr,
        LOG2E: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_VALUE_GAIN: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Blackwell/Hopper TMA FlashAttention + optional ValueGain/Bias + Sigmoid Gate + [B, S, H*D] transpose."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < S

        q = q_desc.load([pid_b, pid_h, m0, 0]).reshape(BLOCK_M, HEAD_DIM)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        offs_n_base = tl.arange(0, BLOCK_N)
        if HAS_BIAS:
            b_base = bias_ptr + pid_h * stride_bh

        full_end = (S // BLOCK_N) * BLOCK_N
        for start_n in range(0, full_end, BLOCK_N):
            k = k_desc.load([pid_b, pid_h, start_n, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k))
            if HAS_BIAS:
                offs_n = start_n + offs_n_base
                bias = tl.load(
                    b_base + offs_m[:, None] * stride_bq + offs_n[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                qk = qk * SM_SCALE_LOG2 + bias * LOG2E
            else:
                qk = qk * SM_SCALE_LOG2
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - m_ij)
            acc = acc * alpha[:, None]
            v = v_desc.load([pid_b, pid_h, start_n, 0]).reshape(BLOCK_N, HEAD_DIM)
            acc = tl.dot(p.to(v.dtype), v, acc)
            l_i = l_i * alpha + l_ij
            m_i = m_ij

        if full_end < S:
            offs_n = full_end + offs_n_base
            mask_n = offs_n < S
            k = k_desc.load([pid_b, pid_h, full_end, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k))
            if HAS_BIAS:
                bias = tl.load(
                    b_base + offs_m[:, None] * stride_bq + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                qk = qk * SM_SCALE_LOG2 + bias * LOG2E
            else:
                qk = qk * SM_SCALE_LOG2
            qk = tl.where(mask_n[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - m_ij)
            acc = acc * alpha[:, None]
            v = v_desc.load([pid_b, pid_h, full_end, 0]).reshape(BLOCK_N, HEAD_DIM)
            acc = tl.dot(p.to(v.dtype), v, acc)
            l_i = l_i * alpha + l_ij
            m_i = m_ij

        acc = acc / l_i[:, None]
        if HAS_VALUE_GAIN:
            v_self = tl.load(
                v_ptr + pid_b * stride_vb + pid_h * stride_vh + offs_m[:, None] * stride_vs + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            vg = tl.load(vgain_ptr + pid_h).to(tl.float32)
            acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + vg * v_self

        g_raw = tl.load(gate_ptr + pid_b * stride_gb + offs_m * stride_gs + pid_h, mask=mask_m, other=0.0).to(
            tl.float32
        )
        g = tl.sigmoid(g_raw).to(out_ptr.dtype.element_ty).to(tl.float32)
        out = (acc.to(out_ptr.dtype.element_ty).to(tl.float32) * g[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + pid_b * stride_ob + offs_m[:, None] * stride_os + (pid_h * HEAD_DIM + offs_d[None, :]),
            out,
            mask=mask_m[:, None],
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=2, num_warps=4),
        ],
        key=["S", "HAS_VALUE_GAIN", "HAS_BIAS"],
    )
    @triton.jit
    def _flash_attn_gated_out_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        gate_ptr,
        vgain_ptr,
        bias_ptr,
        out_ptr,
        S,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_gb,
        stride_gs,
        stride_bh,
        stride_bq,
        stride_ob,
        stride_os,
        HEAD_DIM: tl.constexpr,
        SM_SCALE_LOG2: tl.constexpr,
        LOG2E: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_VALUE_GAIN: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Fused FlashAttention + optional ValueGain/Bias + Sigmoid Gate + [B, S, H*D] transpose (non-TMA fallback)."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < S

        q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
        k_base = k_ptr + pid_b * stride_qb + pid_h * stride_qh
        v_base = v_ptr + pid_b * stride_qb + pid_h * stride_qh

        q = tl.load(q_base + offs_m[:, None] * stride_qs + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        offs_n_base = tl.arange(0, BLOCK_N)
        if HAS_BIAS:
            b_base = bias_ptr + pid_h * stride_bh

        full_end = (S // BLOCK_N) * BLOCK_N
        for start_n in range(0, full_end, BLOCK_N):
            offs_n = start_n + offs_n_base
            k = tl.load(k_base + offs_n[:, None] * stride_qs + offs_d[None, :])
            qk = tl.dot(q, tl.trans(k))
            if HAS_BIAS:
                bias = tl.load(
                    b_base + offs_m[:, None] * stride_bq + offs_n[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                qk = qk * SM_SCALE_LOG2 + bias * LOG2E
            else:
                qk = qk * SM_SCALE_LOG2
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - m_ij)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + offs_n[:, None] * stride_qs + offs_d[None, :])
            acc = tl.dot(p.to(v.dtype), v, acc)
            l_i = l_i * alpha + l_ij
            m_i = m_ij

        if full_end < S:
            offs_n = full_end + offs_n_base
            mask_n = offs_n < S
            k = tl.load(k_base + offs_n[:, None] * stride_qs + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k))
            if HAS_BIAS:
                bias = tl.load(
                    b_base + offs_m[:, None] * stride_bq + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                qk = qk * SM_SCALE_LOG2 + bias * LOG2E
            else:
                qk = qk * SM_SCALE_LOG2
            qk = tl.where(mask_n[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - m_ij)
            acc = acc * alpha[:, None]
            v = tl.load(v_base + offs_n[:, None] * stride_qs + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            acc = tl.dot(p.to(v.dtype), v, acc)
            l_i = l_i * alpha + l_ij
            m_i = m_ij

        acc = acc / l_i[:, None]
        if HAS_VALUE_GAIN:
            v_self = tl.load(v_base + offs_m[:, None] * stride_qs + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(
                tl.float32
            )
            vg = tl.load(vgain_ptr + pid_h).to(tl.float32)
            acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + vg * v_self

        g_raw = tl.load(gate_ptr + pid_b * stride_gb + offs_m * stride_gs + pid_h, mask=mask_m, other=0.0).to(
            tl.float32
        )
        g = tl.sigmoid(g_raw).to(out_ptr.dtype.element_ty).to(tl.float32)
        out = (acc.to(out_ptr.dtype.element_ty).to(tl.float32) * g[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + pid_b * stride_ob + offs_m[:, None] * stride_os + (pid_h * HEAD_DIM + offs_d[None, :]),
            out,
            mask=mask_m[:, None],
        )

    @triton.jit
    def _swiglu_kernel(
        x_ptr,
        out_ptr,
        stride_xm,
        stride_om,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        GATE_FIRST: tl.constexpr,
    ):
        """Fuses chunk(2, dim=-1) + silu(gate) * value."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        base = x_ptr + row * stride_xm
        if GATE_FIRST:
            gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            val = tl.load(base + H + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            val = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            gate = tl.load(base + H + offs, mask=mask, other=0.0).to(tl.float32)
        silu_gate = (gate * tl.sigmoid(gate)).to(out_ptr.dtype.element_ty).to(tl.float32)
        out = (val * silu_gate).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_om + offs, out, mask=mask)


def triton_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-24) -> Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.reshape(-1, D).contiguous()
    M = x_2d.shape[0]
    out = torch.empty_like(x_2d)
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    _rmsnorm_kernel[(M,)](
        x_2d, weight, out, x_2d.stride(0), out.stride(0), D=D, EPS=eps, BLOCK_D=BLOCK_D, num_warps=num_warps
    )
    return out.view(orig_shape)


def triton_residual_rmsnorm(
    x: Tensor, delta: Tensor, weight: Tensor, eps: float = 1e-24, *, return_sum: bool = True
) -> tuple[Tensor, Tensor] | Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.reshape(-1, D).contiguous()
    d_2d = delta.reshape(-1, D).contiguous()
    M = x_2d.shape[0]
    norm_out = torch.empty_like(x_2d)
    sum_out = torch.empty_like(x_2d) if return_sum else norm_out
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    _residual_rmsnorm_kernel[(M,)](
        x_2d,
        d_2d,
        weight,
        sum_out,
        norm_out,
        x_2d.stride(0),
        d_2d.stride(0),
        sum_out.stride(0),
        norm_out.stride(0),
        D=D,
        EPS=eps,
        BLOCK_D=BLOCK_D,
        WRITE_SUM=return_sum,
        num_warps=num_warps,
    )
    if return_sum:
        return sum_out.view(orig_shape), norm_out.view(orig_shape)
    return norm_out.view(orig_shape)


def triton_residual_rmsnorm_transpose_rmsnorm(
    x: Tensor,
    delta: Tensor,
    post_weight: Tensor,
    next_weight: Tensor | None,
    batch: int,
    n_dim: int,
    f_dim: int,
    eps: float = 1e-24,
) -> tuple[Tensor, Tensor | None]:
    """x, delta: [B*N, F, D] -> out, out_norm: [B*F, N, D]."""
    D = x.shape[-1]
    x_c = x.contiguous()
    d_c = delta.contiguous()
    out = torch.empty((batch * f_dim, n_dim, D), device=x.device, dtype=x.dtype)
    write_next = next_weight is not None
    out_norm = torch.empty_like(out) if write_next else out
    nw = next_weight if write_next else post_weight
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    _residual_rmsnorm_transpose_rmsnorm_kernel[(batch * n_dim * f_dim,)](
        x_c,
        d_c,
        post_weight,
        nw,
        out,
        out_norm,
        n_dim,
        f_dim,
        D=D,
        EPS=eps,
        BLOCK_D=BLOCK_D,
        WRITE_NEXT_NORM=write_next,
        num_warps=num_warps,
    )
    return out, (out_norm if write_next else None)


def triton_residual_rmsnorm_add_adapter_transpose(
    x: Tensor,
    delta: Tensor,
    post_weight: Tensor,
    adapter_res: Tensor,
    next_weight: Tensor | None,
    batch: int,
    f_dim: int,
    n_dim: int,
    eps: float = 1e-24,
    *,
    do_transpose: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """x, delta: [B*F, N, D], adapter_res: [B, adapter_f, 1, D]."""
    D = x.shape[-1]
    x_c = x.contiguous()
    d_c = delta.contiguous()
    ad_c = adapter_res.contiguous()
    adapter_f = adapter_res.shape[1]
    if do_transpose:
        out = torch.empty((batch * n_dim, f_dim, D), device=x.device, dtype=x.dtype)
    else:
        out = torch.empty((batch, f_dim, n_dim, D), device=x.device, dtype=x.dtype)
    write_next = next_weight is not None
    out_norm = torch.empty_like(out) if write_next else out
    nw = next_weight if write_next else post_weight
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 1024 else 8
    _residual_rmsnorm_add_adapter_transpose_kernel[(batch * f_dim * n_dim,)](
        x_c,
        d_c,
        post_weight,
        ad_c,
        nw,
        out,
        out_norm,
        f_dim,
        n_dim,
        adapter_f,
        D=D,
        EPS=eps,
        BLOCK_D=BLOCK_D,
        DO_TRANSPOSE=do_transpose,
        WRITE_NEXT_NORM=write_next,
        num_warps=num_warps,
    )
    return out, (out_norm if write_next else None)


def triton_qkv_rope_split(
    qkv: Tensor, cos: Tensor, sin: Tensor, heads: int, head_dim: int
) -> tuple[Tensor, Tensor, Tensor]:
    """qkv: [B, S, 3*H*D], cos/sin: [S, D//2] (fp32) -> q, k, v: [B, H, S, D]."""
    B, S, _ = qkv.shape
    qkv_c = qkv.contiguous()
    q = torch.empty((B, heads, S, head_dim), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty((B, heads, S, head_dim), device=qkv.device, dtype=qkv.dtype)
    v = torch.empty((B, heads, S, head_dim), device=qkv.device, dtype=qkv.dtype)
    BLOCK_S = 32
    grid = (triton.cdiv(S, BLOCK_S), heads, B)
    _qkv_rope_split_kernel[grid](
        qkv_c,
        cos,
        sin,
        q,
        k,
        v,
        S,
        qkv_c.stride(0),
        qkv_c.stride(1),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        H=heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        BLOCK_S=BLOCK_S,
        num_warps=4,
    )
    return q, k, v


def triton_flash_attn_gated_out(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    value_gain: Tensor | None = None,
    bias: Tensor | None = None,
) -> Tensor:
    """Fused FlashAttention + optional ValueGain/Bias + Sigmoid Gate + [B, S, H*D] transpose."""
    B, H, S, D = q.shape
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    gate_c = gate.contiguous()
    out = torch.empty((B, S, H * D), device=q.device, dtype=q.dtype)
    has_vg = value_gain is not None
    has_bias = bias is not None
    vg_c = value_gain.contiguous().view(-1) if has_vg else gate_c
    b_c = bias.contiguous() if has_bias else gate_c
    log2e = 1.4426950408889634
    sm_scale_log2 = (1.0 / math.sqrt(D)) * log2e
    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), H, B)
    if can_use_tma(q_c) and S >= 64:
        qd = TensorDescriptor.from_tensor(q_c, [1, 1, 64, D])
        kd = TensorDescriptor.from_tensor(k_c, [1, 1, 64, D])
        vd = TensorDescriptor.from_tensor(v_c, [1, 1, 64, D])
        _tma_flash_attn_gated_out_kernel[grid](
            qd,
            kd,
            vd,
            v_c,
            gate_c,
            vg_c,
            b_c,
            out,
            S,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            gate_c.stride(0),
            gate_c.stride(1),
            b_c.stride(0) if has_bias else 0,
            b_c.stride(1) if has_bias else 0,
            out.stride(0),
            out.stride(1),
            HEAD_DIM=D,
            SM_SCALE_LOG2=sm_scale_log2,
            LOG2E=log2e,
            HAS_VALUE_GAIN=has_vg,
            HAS_BIAS=has_bias,
        )
        return out
    _flash_attn_gated_out_kernel[grid](
        q_c,
        k_c,
        v_c,
        gate_c,
        vg_c,
        b_c,
        out,
        S,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        gate_c.stride(0),
        gate_c.stride(1),
        b_c.stride(0) if has_bias else 0,
        b_c.stride(1) if has_bias else 0,
        out.stride(0),
        out.stride(1),
        HEAD_DIM=D,
        SM_SCALE_LOG2=sm_scale_log2,
        LOG2E=log2e,
        HAS_VALUE_GAIN=has_vg,
        HAS_BIAS=has_bias,
    )
    return out


def triton_gated_attn_out(
    attended: Tensor,
    gate: Tensor,
    v: Tensor | None = None,
    value_gain: Tensor | None = None,
) -> Tensor:
    """attended: [B, H, S, D], gate: [B, S, H] -> [B, S, H*D]."""
    B, H, S, D = attended.shape
    att_c = attended.contiguous()
    gate_c = gate.contiguous()
    has_vg = value_gain is not None and v is not None
    v_c = v.contiguous() if has_vg else att_c
    vg_c = value_gain.contiguous().view(-1) if has_vg else gate_c
    out = torch.empty((B, S, H * D), device=attended.device, dtype=attended.dtype)
    BLOCK_S = 32
    grid = (triton.cdiv(S, BLOCK_S), H, B)
    _gated_attn_out_kernel[grid](
        att_c,
        gate_c,
        v_c,
        vg_c,
        out,
        S,
        att_c.stride(0),
        att_c.stride(1),
        att_c.stride(2),
        gate_c.stride(0),
        gate_c.stride(1),
        out.stride(0),
        out.stride(1),
        HEAD_DIM=D,
        BLOCK_S=BLOCK_S,
        HAS_VALUE_GAIN=has_vg,
        num_warps=4,
    )
    return out


def triton_qkv_gate_linear_rope_split(
    x: Tensor,
    qkv_weight: Tensor,
    gate_weight: Tensor,
    gate_bias: Tensor,
    cos: Tensor,
    sin: Tensor,
    heads: int,
    head_dim: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused 2-head QKV GEMM + fp32 RoPE + Split + Gate GEMM: returns q, k, v [B, H, S, D] and gate [B, S, H]."""
    B, S, K = x.shape
    M = B * S
    x_2d = x.reshape(M, K).contiguous()
    q = torch.empty((B, heads, S, head_dim), device=x.device, dtype=x.dtype)
    k = torch.empty((B, heads, S, head_dim), device=x.device, dtype=x.dtype)
    v = torch.empty((B, heads, S, head_dim), device=x.device, dtype=x.dtype)
    gate = torch.empty((B, S, heads), device=x.device, dtype=x.dtype)
    gate_2d = gate.reshape(M, heads)
    n_tiles = (3 * heads) // 2 + 1
    gate_n = max(16, triton.next_power_of_2(heads))
    grid = lambda meta: ((M // meta["BLOCK_M"]) * n_tiles,)
    if can_use_tma(x) and qkv_weight.is_contiguous():
        xd = TensorDescriptor.from_tensor(x_2d, [128, 32])
        wd = TensorDescriptor.from_tensor(qkv_weight, [2 * head_dim, 32])
        _tma_qkv_gate_linear_rope_split_kernel[grid](
            xd,
            wd,
            gate_weight,
            gate_bias,
            cos,
            sin,
            q,
            k,
            v,
            gate_2d,
            M,
            S,
            K,
            gate_weight.stride(0),
            gate_weight.stride(1),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            gate_2d.stride(0),
            H=heads,
            HEAD_DIM=head_dim,
            HALF_DIM=head_dim // 2,
            GATE_N=gate_n,
        )
        return q, k, v, gate
    _qkv_gate_linear_rope_split_kernel[grid](
        x_2d,
        qkv_weight,
        gate_weight,
        gate_bias,
        cos,
        sin,
        q,
        k,
        v,
        gate_2d,
        M,
        S,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        qkv_weight.stride(0),
        qkv_weight.stride(1),
        gate_weight.stride(0),
        gate_weight.stride(1),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        gate_2d.stride(0),
        H=heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        GATE_N=gate_n,
    )
    return q, k, v, gate


def triton_qkv_linear_rope_split(
    x: Tensor, weight: Tensor, cos: Tensor, sin: Tensor, heads: int, head_dim: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused QKV GEMM + fp32 RoPE + Split: x [B, S, K], weight [3*H*D, K] -> q, k, v [B, H, S, D]."""
    B, S, K = x.shape
    M = B * S
    x_2d = x.reshape(M, K).contiguous()
    q = torch.empty((B, heads, S, head_dim), device=x.device, dtype=x.dtype)
    k = torch.empty((B, heads, S, head_dim), device=x.device, dtype=x.dtype)
    v = torch.empty((B, heads, S, head_dim), device=x.device, dtype=x.dtype)
    grid = lambda meta: ((M // meta["BLOCK_M"]) * (3 * heads),)
    _qkv_linear_rope_split_kernel[grid](
        x_2d,
        weight,
        cos,
        sin,
        q,
        k,
        v,
        M,
        S,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        H=heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
    )
    return q, k, v


def triton_linear_add(x: Tensor, weight: Tensor, residual: Tensor) -> Tensor:
    """Fused BF16/FP16 Linear (no bias) + Residual Add: x @ weight.T + residual."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    M = x.numel() // K
    x_2d = x.reshape(M, K).contiguous()
    r_2d = residual.reshape(M, N).contiguous()
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = lambda meta: ((M // meta["BLOCK_M"]) * (N // meta["BLOCK_N"]),)
    _linear_add_kernel[grid](
        x_2d,
        weight,
        r_2d,
        out,
        M,
        N,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        r_2d.stride(0),
        r_2d.stride(1),
        out.stride(0),
        out.stride(1),
    )
    return out.view(orig_shape)


def triton_linear_gelu(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Fused BF16/FP16 Linear + Bias + exact GELU: x [..., K], weight [N, K], bias [N] -> [..., N]."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = x.reshape(-1, K).contiguous()
    M = x_2d.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = lambda meta: ((M // meta["BLOCK_M"]) * (N // meta["BLOCK_N"]),)
    if can_use_tma(x) and weight.is_contiguous():
        xd = TensorDescriptor.from_tensor(x_2d, [128, 32])
        wd = TensorDescriptor.from_tensor(weight, [128, 32])
        od = TensorDescriptor.from_tensor(out, [128, 128])
        out_tl_dtype = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16
        _tma_linear_gelu_kernel[grid](xd, wd, bias, od, M, N, K, OUT_DTYPE=out_tl_dtype)
        return out.view(*orig_shape[:-1], N)
    _linear_gelu_kernel[grid](
        x_2d,
        weight,
        bias,
        out,
        M,
        N,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
    )
    return out.view(*orig_shape[:-1], N)


def triton_row_complete_linear_add_rmsnorm(
    x: Tensor, weight: Tensor, residual: Tensor, norm_weight: Tensor, eps: float = 1e-24
) -> tuple[Tensor, Tensor]:
    """Row-complete GEMM + Residual Add + RMSNorm: returns (x @ w.T + residual, rmsnorm(...))."""
    orig_shape = x.shape
    K = orig_shape[-1]
    D = weight.shape[0]
    M = x.numel() // K
    x_2d = x.reshape(M, K).contiguous()
    r_2d = residual.reshape(M, D).contiguous()
    sum_out = torch.empty((M, D), device=x.device, dtype=x.dtype)
    norm_out = torch.empty((M, D), device=x.device, dtype=x.dtype)
    grid = lambda meta: (M // meta["BLOCK_M"],)
    if can_use_tma(x) and weight.is_contiguous():
        xd = TensorDescriptor.from_tensor(x_2d, [64, 32])
        wd = TensorDescriptor.from_tensor(weight, [D, 32])
        _tma_rc_linear_add_rmsnorm_kernel[grid](xd, wd, r_2d, norm_weight, sum_out, norm_out, M, K, D=D, EPS=eps)
        return sum_out.view(orig_shape), norm_out.view(orig_shape)
    _row_complete_linear_add_rmsnorm_kernel[grid](
        x_2d,
        weight,
        r_2d,
        norm_weight,
        sum_out,
        norm_out,
        M,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        r_2d.stride(0),
        sum_out.stride(0),
        norm_out.stride(0),
        D=D,
        EPS=eps,
    )
    return sum_out.view(orig_shape), norm_out.view(orig_shape)


def triton_row_complete_ffn_out_transpose_rmsnorm(
    h: Tensor,
    weight: Tensor,
    bias: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    next_weight: Tensor | None,
    batch: int,
    n_dim: int,
    f_dim: int,
    eps: float = 1e-24,
) -> tuple[Tensor, Tensor | None]:
    """Row-complete FFN Out GEMM + Bias + Residual + PostNorm + Transpose [B*N,F,D]->[B*F,N,D] + optional NextNorm."""
    K = h.shape[-1]
    D = weight.shape[0]
    M = batch * n_dim * f_dim
    h_2d = h.reshape(M, K).contiguous()
    r_2d = residual.reshape(M, D).contiguous()
    out = torch.empty((batch * f_dim, n_dim, D), device=h.device, dtype=h.dtype)
    write_next = next_weight is not None
    out_norm = torch.empty_like(out) if write_next else out
    nw = next_weight if write_next else post_weight
    grid = lambda meta: (M // meta["BLOCK_M"],)
    if can_use_tma(h) and weight.is_contiguous():
        hd = TensorDescriptor.from_tensor(h_2d, [64, 32])
        wd = TensorDescriptor.from_tensor(weight, [D, 32])
        _tma_rc_ffn_out_transpose_kernel[grid](
            hd, wd, bias, r_2d, post_weight, nw, out, out_norm, M, K, n_dim, f_dim, D=D, EPS=eps, WRITE_NEXT_NORM=write_next
        )
        return out, (out_norm if write_next else None)
    _row_complete_ffn_out_transpose_kernel[grid](
        h_2d,
        weight,
        bias,
        r_2d,
        post_weight,
        nw,
        out,
        out_norm,
        M,
        K,
        n_dim,
        f_dim,
        h_2d.stride(0),
        h_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        D=D,
        EPS=eps,
        WRITE_NEXT_NORM=write_next,
    )
    return out, (out_norm if write_next else None)


def triton_row_complete_ffn_out_add_adapter_transpose(
    h: Tensor,
    weight: Tensor,
    bias: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    adapter_res: Tensor,
    next_weight: Tensor | None,
    batch: int,
    f_dim: int,
    n_dim: int,
    eps: float = 1e-24,
    *,
    do_transpose: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Row-complete FFN Out GEMM + Bias + Residual + PostNorm + Adapter + optional Transpose + optional NextNorm."""
    K = h.shape[-1]
    D = weight.shape[0]
    M = batch * f_dim * n_dim
    h_2d = h.reshape(M, K).contiguous()
    r_2d = residual.reshape(M, D).contiguous()
    ad_c = adapter_res.contiguous()
    adapter_f = adapter_res.shape[1]
    if do_transpose:
        out = torch.empty((batch * n_dim, f_dim, D), device=h.device, dtype=h.dtype)
    else:
        out = torch.empty((batch, f_dim, n_dim, D), device=h.device, dtype=h.dtype)
    write_next = next_weight is not None
    out_norm = torch.empty_like(out) if write_next else out
    nw = next_weight if write_next else post_weight
    grid = lambda meta: (M // meta["BLOCK_M"],)
    if can_use_tma(h) and weight.is_contiguous():
        hd = TensorDescriptor.from_tensor(h_2d, [64, 32])
        wd = TensorDescriptor.from_tensor(weight, [D, 32])
        _tma_rc_ffn_out_add_adapter_transpose_kernel[grid](
            hd,
            wd,
            bias,
            r_2d,
            post_weight,
            ad_c,
            nw,
            out,
            out_norm,
            M,
            K,
            f_dim,
            n_dim,
            adapter_f,
            D=D,
            EPS=eps,
            DO_TRANSPOSE=do_transpose,
            WRITE_NEXT_NORM=write_next,
        )
        return out, (out_norm if write_next else None)
    _row_complete_ffn_out_add_adapter_transpose_kernel[grid](
        h_2d,
        weight,
        bias,
        r_2d,
        post_weight,
        ad_c,
        nw,
        out,
        out_norm,
        M,
        K,
        f_dim,
        n_dim,
        adapter_f,
        h_2d.stride(0),
        h_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        D=D,
        EPS=eps,
        DO_TRANSPOSE=do_transpose,
        WRITE_NEXT_NORM=write_next,
    )
    return out, (out_norm if write_next else None)


def triton_swiglu(x: Tensor, *, gate_first: bool = False) -> Tensor:
    """Fuses x.chunk(2, dim=-1) + silu(gate) * value."""
    orig_shape = x.shape
    H = orig_shape[-1] // 2
    x_2d = x.reshape(-1, 2 * H).contiguous()
    M = x_2d.shape[0]
    out = torch.empty((M, H), device=x.device, dtype=x.dtype)
    BLOCK_H = triton.next_power_of_2(H)
    num_warps = 4 if BLOCK_H <= 1024 else 8
    _swiglu_kernel[(M,)](
        x_2d,
        out,
        x_2d.stride(0),
        out.stride(0),
        H=H,
        BLOCK_H=BLOCK_H,
        GATE_FIRST=gate_first,
        num_warps=num_warps,
    )
    return out.view(*orig_shape[:-1], H)
