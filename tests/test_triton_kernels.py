# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F

import stem_fission.triton_kernels as tk
from stem_fission.rotary import apply_rotary
from stem_fission.separator import HEAD_DIM, SAMPLE_RATE, Separator, SeparatorConfig, _rotary, _rotary_cos_sin


@unittest.skipUnless(torch.cuda.is_available() and tk.HAS_TRITON, "requires CUDA and Triton")
class TritonKernelsTest(unittest.TestCase):
    def test_fused_kernels_match_pytorch_reference(self) -> None:
        torch.manual_seed(0)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        B, F_DIM, N_DIM, D = 1, 128, 128, 512
        H = D // HEAD_DIM

        x = torch.randn(N_DIM, F_DIM, D, device=device, dtype=dtype)
        delta = torch.randn_like(x)
        w = torch.randn(D, device=device, dtype=dtype)
        w2 = torch.randn(D, device=device, dtype=dtype)

        # RMSNorm
        torch.testing.assert_close(tk.triton_rmsnorm(x, w, 1e-24), F.rms_norm(x, (D,), w, 1e-24), rtol=2e-2, atol=2e-2)

        # Residual + RMSNorm
        s_tri, n_tri = tk.triton_residual_rmsnorm(x, delta, w, 1e-24, return_sum=True)
        s_ref = x + delta
        n_ref = F.rms_norm(s_ref, (D,), w, 1e-24)
        torch.testing.assert_close(s_tri, s_ref, rtol=0, atol=0)
        torch.testing.assert_close(n_tri, n_ref, rtol=2e-2, atol=2e-2)

        # QKV + Gate GEMM + RoPE + Split (2-head)
        w_qkv = torch.randn(3 * H * HEAD_DIM, D, device=device, dtype=dtype) * 0.02
        w_gate = torch.randn(H, D, device=device, dtype=dtype) * 0.02
        b_gate = torch.randn(H, device=device, dtype=dtype) * 0.02
        rot = _rotary(F_DIM, device)
        cos, sin = _rotary_cos_sin(F_DIM, device)
        q_tri, k_tri, v_tri, gate_tri = tk.triton_qkv_gate_linear_rope_split(x, w_qkv, w_gate, b_gate, cos, sin, H, HEAD_DIM)
        q_ref, k_ref, v_ref = F.linear(x, w_qkv).unflatten(-1, (3, H, HEAD_DIM)).permute(2, 0, 3, 1, 4)
        gate_ref = F.linear(x, w_gate, b_gate)
        torch.testing.assert_close(q_tri, apply_rotary(q_ref, rot), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(k_tri, apply_rotary(k_ref, rot), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(v_tri, v_ref.contiguous(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(gate_tri, gate_ref, rtol=2e-2, atol=2e-2)

        # Gated attention output (+ value_gain)
        att = torch.randn(N_DIM, H, F_DIM, HEAD_DIM, device=device, dtype=dtype)
        gate = torch.randn(N_DIM, F_DIM, H, device=device, dtype=dtype)
        vg = torch.randn(H, 1, 1, device=device, dtype=dtype)
        g_tri = tk.triton_gated_attn_out(att, gate, v_tri, vg)
        g_ref = ((att + vg * v_tri).transpose(1, 2) * gate.sigmoid().unsqueeze(-1)).flatten(-2)
        torch.testing.assert_close(g_tri, g_ref, rtol=2e-2, atol=2e-2)

        # Fused FlashAttention + ValueGain + Bias + Sigmoid Gate + Transpose
        bias_fa = torch.randn(H, F_DIM, F_DIM, device=device, dtype=dtype) * 0.1
        fa_tri = tk.triton_flash_attn_gated_out(q_tri, k_tri, v_tri, gate, vg, bias_fa)
        fa_att_ref = F.scaled_dot_product_attention(q_tri, k_tri, v_tri, attn_mask=bias_fa.unsqueeze(0))
        fa_ref = ((fa_att_ref + vg * v_tri).transpose(1, 2) * gate.sigmoid().unsqueeze(-1)).flatten(-2)
        torch.testing.assert_close(fa_tri, fa_ref, rtol=2e-2, atol=2e-2)

        # Fused Linear + GELU
        w_ff = torch.randn(4 * D, D, device=device, dtype=dtype) * 0.02
        b_ff = torch.randn(4 * D, device=device, dtype=dtype) * 0.02
        torch.testing.assert_close(
            tk.triton_linear_gelu(x, w_ff, b_ff), F.gelu(F.linear(x, w_ff, b_ff)), rtol=2e-2, atol=2e-2
        )

        # Fused Linear + Residual Add
        w_out = torch.randn(D, D, device=device, dtype=dtype) * 0.02
        torch.testing.assert_close(
            tk.triton_linear_add(x, w_out, delta), F.linear(x, w_out) + delta, rtol=2e-2, atol=2e-2
        )

        # SwiGLU
        xs = torch.randn(F_DIM, N_DIM, 2 * D, device=device, dtype=dtype)
        val, g = xs.chunk(2, dim=-1)
        torch.testing.assert_close(tk.triton_swiglu(xs, gate_first=False), val * F.silu(g), rtol=2e-2, atol=2e-2)

        # Row-complete AttnOut + Residual + RMSNorm
        s_rc, n_rc = tk.triton_row_complete_linear_add_rmsnorm(x, w_out, delta, w, 1e-24)
        s_rc_ref = F.linear(x, w_out) + delta
        n_rc_ref = F.rms_norm(s_rc_ref, (D,), w, 1e-24)
        torch.testing.assert_close(s_rc, s_rc_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(n_rc, n_rc_ref, rtol=2e-2, atol=2e-2)

        # Row-complete FFNOut + Bias + Residual + PostNorm + Transpose + NextNorm
        h_ff = torch.randn(N_DIM, F_DIM, 4 * D, device=device, dtype=dtype)
        w_ff2 = torch.randn(D, 4 * D, device=device, dtype=dtype) * 0.02
        b_ff2 = torch.randn(D, device=device, dtype=dtype) * 0.02
        y_rc, yn_rc = tk.triton_row_complete_ffn_out_transpose_rmsnorm(
            h_ff, w_ff2, b_ff2, delta, w, w2, B, N_DIM, F_DIM, 1e-24
        )
        y_rc_ref = F.rms_norm(F.linear(h_ff, w_ff2, b_ff2) + delta, (D,), w, 1e-24).unflatten(0, (B, N_DIM)).transpose(1, 2).flatten(0, 1)
        yn_rc_ref = F.rms_norm(y_rc_ref, (D,), w2, 1e-24)
        torch.testing.assert_close(y_rc, y_rc_ref, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(yn_rc, yn_rc_ref, rtol=5e-2, atol=5e-2)

        # Cross-block fused boundary (time -> band)
        y_tri, yn_tri = tk.triton_residual_rmsnorm_transpose_rmsnorm(x, delta, w, w2, B, N_DIM, F_DIM, 1e-24)
        y_ref = F.rms_norm(x + delta, (D,), w, 1e-24).unflatten(0, (B, N_DIM)).transpose(1, 2).flatten(0, 1)
        yn_ref = F.rms_norm(y_ref, (D,), w2, 1e-24)
        torch.testing.assert_close(y_tri, y_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(yn_tri, yn_ref, rtol=2e-2, atol=2e-2)

    def test_separator_variants_match_eager_on_cuda(self) -> None:
        configs = {
            "refinement": SeparatorConfig(
                stems=1, dim=128, heads=2, bands=128, spectral_dim=32, spectral_heads=2, feature_layers=2,
                strides=(1, 1), refinement_passes=2,
            ),
            "pyramid": SeparatorConfig(
                stems=4, dim=128, heads=2, bands=128, spectral_dim=32, spectral_heads=2, feature_layers=2,
                strides=(1, 2, 1), conv_kernel=3, value_gain=True,
            ),
            "band_bias": SeparatorConfig(
                stems=1, dim=128, heads=2, bands=128, spectral_dim=32, spectral_heads=2, feature_layers=2,
                strides=(1, 1), value_gain=True, band_bias=True,
            ),
        }
        mixture = 0.1 * torch.randn(1, 2, SAMPLE_RATE, device="cuda")
        features = torch.randn(1, 100, 2, 1024, device="cuda", dtype=torch.bfloat16)

        for name, cfg in configs.items():
            with self.subTest(name):
                torch.manual_seed(0)
                sep = Separator(cfg).to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
                for p in sep.parameters():
                    p.normal_(std=0.05)

                tk.HAS_TRITON = False
                try:
                    with torch.inference_mode():
                        ref = sep(mixture, features, passes=2)
                finally:
                    tk.HAS_TRITON = True

                with torch.inference_mode():
                    tri = sep(mixture, features, passes=2)

                self.assertEqual(tri.shape, ref.shape)
                self.assertTrue(tri.isfinite().all())
                torch.testing.assert_close(tri, ref, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    unittest.main()
