# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Separator: a transformer over time and frequency that masks the mixture's spectrogram."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from stem_fission.rotary import apply_rotary, rotary_embedding
from stem_fission.triton_kernels import (
    can_use_row_complete_mm,
    can_use_triton,
    can_use_triton_mm,
    triton_flash_attn_gated_out,
    triton_gated_attn_out,
    triton_linear_add,
    triton_linear_gelu,
    triton_qkv_gate_linear_rope_split,
    triton_qkv_linear_rope_split,
    triton_qkv_rope_split,
    triton_residual_rmsnorm,
    triton_residual_rmsnorm_add_adapter_transpose,
    triton_residual_rmsnorm_transpose_rmsnorm,
    triton_rmsnorm,
    triton_row_complete_ffn_out_add_adapter_transpose,
    triton_row_complete_ffn_out_transpose_rmsnorm,
    triton_row_complete_linear_add_rmsnorm,
    triton_swiglu,
)

SAMPLE_RATE = 44100
CHANNELS = 2
N_FFT = 2048
HOP_LENGTH = 441
N_FREQS = N_FFT // 2 + 1
HEAD_DIM = 64


@dataclass(frozen=True)
class SeparatorConfig:
    """Configuration of a :class:`Separator`.

    Attributes:
        stems: Number of stems the separator returns.
        dim: Width of the band tokens.
        heads: Attention heads of the transformer blocks.
        bands: Band tokens per spectrogram frame.
        spectral_dim: Width of the attention between frequency bins and bands.
        spectral_heads: Heads of the attention between frequency bins and bands.
        feature_layers: Encoder layers that condition the separator.
        feature_dim: Width of the encoder features.
        refinement_passes: Number of refinement passes with their own embedding, or 0
            for a separator that estimates the stems in a single pass.
        strides: Time stride of each axial layer.
        conv_kernel: Kernel size of the convolution in the time blocks, or 0 for none.
        value_gain: Whether attention heads add a multiple of their own values.
        band_bias: Whether attention across bands has a learned bias per pair of bands.
    """

    stems: int
    dim: int
    heads: int
    bands: int
    spectral_dim: int
    spectral_heads: int
    feature_layers: int
    feature_dim: int = 1024
    refinement_passes: int = 0
    strides: tuple[int, ...] = (1,) * 8
    conv_kernel: int = 0
    value_gain: bool = False
    band_bias: bool = False


def _sdpa_with_bias(q: Tensor, k: Tensor, v: Tensor, bias_4d: Tensor) -> Tensor:
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=bias_4d)
        except RuntimeError:
            pass
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias_4d)


def rms_norm(dim: int, eps: float = 1e-24) -> nn.RMSNorm:
    return nn.RMSNorm(dim, eps=eps)


class Attention(nn.Module):
    """Rotary self-attention with a sigmoid gate on the output of each head."""

    def __init__(self, dim: int, heads: int, value_gain: bool, bias_length: int = 0) -> None:
        super().__init__()
        self.heads = heads
        self.norm = rms_norm(dim)
        self.qkv = nn.Linear(dim, 3 * heads * HEAD_DIM, bias=False)
        self.gate = nn.Linear(dim, heads)
        self.out = nn.Linear(heads * HEAD_DIM, dim, bias=False)
        self.value_gain = nn.Parameter(torch.zeros(heads, 1, 1)) if value_gain else None
        self.bias = nn.Parameter(torch.zeros(heads, bias_length, bias_length)) if bias_length else None

    def forward(
        self,
        x: Tensor,
        rotary: Tensor,
        *,
        pre_normed: Tensor | None = None,
        cos_sin: tuple[Tensor, Tensor] | None = None,
        residual: Tensor | None = None,
        post_rms_norm: nn.RMSNorm | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        attn_mask = None if self.bias is None else self.bias.unsqueeze(0)
        if can_use_triton(x) and cos_sin is not None:
            x_norm = triton_rmsnorm(x, self.norm.weight, self.norm.eps) if pre_normed is None else pre_normed
            cos, sin = cos_sin
            if can_use_triton_mm(x_norm, self.qkv.weight):
                if self.heads % 2 == 0:
                    q, k, v, gate = triton_qkv_gate_linear_rope_split(
                        x_norm, self.qkv.weight, self.gate.weight, self.gate.bias, cos, sin, self.heads, HEAD_DIM
                    )
                else:
                    q, k, v = triton_qkv_linear_rope_split(x_norm, self.qkv.weight, cos, sin, self.heads, HEAD_DIM)
                    gate = self.gate(x_norm)
            else:
                q, k, v = triton_qkv_rope_split(self.qkv(x_norm), cos, sin, self.heads, HEAD_DIM)
                gate = self.gate(x_norm)
            if q.dtype in (torch.bfloat16, torch.float16) and HEAD_DIM == 64:
                gated = triton_flash_attn_gated_out(q, k, v, gate, self.value_gain, self.bias)
            else:
                if attn_mask is not None:
                    attended = _sdpa_with_bias(q, k, v, attn_mask)
                else:
                    attended = F.scaled_dot_product_attention(q, k, v)
                gated = triton_gated_attn_out(attended, gate, v, self.value_gain)
            if residual is not None and post_rms_norm is not None and can_use_row_complete_mm(gated, self.out.weight):
                return triton_row_complete_linear_add_rmsnorm(
                    gated, self.out.weight, residual, post_rms_norm.weight, post_rms_norm.eps
                )
            if residual is not None and can_use_triton_mm(gated, self.out.weight):
                out_res = triton_linear_add(gated, self.out.weight, residual)
                if post_rms_norm is not None:
                    return out_res, triton_rmsnorm(out_res, post_rms_norm.weight, post_rms_norm.eps)
                return out_res
            out = self.out(gated)
            if residual is None:
                return out
            if post_rms_norm is not None:
                return triton_residual_rmsnorm(residual, out, post_rms_norm.weight, post_rms_norm.eps, return_sum=True)
            return residual + out

        x_norm = self.norm(x) if pre_normed is None else pre_normed
        q, k, v = self.qkv(x_norm).unflatten(-1, (3, self.heads, HEAD_DIM)).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            apply_rotary(q, rotary), apply_rotary(k, rotary), v, attn_mask=attn_mask
        )
        if self.value_gain is not None:
            attended = attended + self.value_gain * v
        gated = attended.transpose(1, 2) * self.gate(x_norm).sigmoid().unsqueeze(-1)
        out = self.out(gated.flatten(-2))
        if residual is None:
            return out
        out_res = residual + out
        if post_rms_norm is not None:
            return out_res, post_rms_norm(out_res)
        return out_res


class GatedConv(nn.Module):
    """Depthwise convolution along the sequence between two pointwise projections."""

    def __init__(self, dim: int, kernel_size: int) -> None:
        super().__init__()
        self.norm_in = rms_norm(dim)
        self.proj_in = nn.Linear(dim, 2 * dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm_out = rms_norm(dim)
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        x = F.glu(self.proj_in(self.norm_in(x)), dim=-1)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.proj_out(F.silu(self.norm_out(x)))


class TransformerBlock(nn.Module):
    """Residual attention, optional convolution and feed-forward layers over a sequence."""

    def __init__(self, config: SeparatorConfig, conv_kernel: int = 0, bias_length: int = 0) -> None:
        super().__init__()
        dim = config.dim
        self.attention = Attention(dim, config.heads, config.value_gain, bias_length)
        self.conv = GatedConv(dim, conv_kernel) if conv_kernel else None
        self.feed_forward = nn.Sequential(rms_norm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norm = rms_norm(dim)

    def forward(
        self,
        x: Tensor,
        rotary: Tensor,
        *,
        pre_normed: Tensor | None = None,
        cos_sin: tuple[Tensor, Tensor] | None = None,
        skip_post_norm: bool = False,
        return_ffn_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if can_use_triton(x) and cos_sin is not None:
            ff_norm, ff_in, _, ff_out = self.feed_forward
            if self.conv is None:
                x, ffn_x = self.attention(
                    x, rotary, pre_normed=pre_normed, cos_sin=cos_sin, residual=x, post_rms_norm=ff_norm
                )
            else:
                x = self.attention(x, rotary, pre_normed=pre_normed, cos_sin=cos_sin, residual=x)
                x = x + self.conv(x)
                ffn_x = triton_rmsnorm(x, ff_norm.weight, ff_norm.eps)
            if can_use_triton_mm(ffn_x, ff_in.weight):
                h = triton_linear_gelu(ffn_x, ff_in.weight, ff_in.bias)
            else:
                h = F.gelu(ff_in(ffn_x))
            if return_ffn_hidden:
                return x, h
            delta = ff_out(h)
            if skip_post_norm:
                return x, delta
            return triton_residual_rmsnorm(x, delta, self.norm.weight, self.norm.eps, return_sum=False)

        x = x + self.attention(x, rotary, pre_normed=pre_normed)
        if self.conv is not None:
            x = x + self.conv(x)
        delta = self.feed_forward(x)
        if skip_post_norm:
            return x, delta
        return self.norm(x + delta)


class AxialLayer(nn.Module):
    """A transformer block along time followed by one along the bands."""

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.time = TransformerBlock(config, conv_kernel=config.conv_kernel)
        self.band = TransformerBlock(config, bias_length=config.bands if config.band_bias else 0)

    def forward(
        self,
        x: Tensor,
        time_rotary: Tensor,
        band_rotary: Tensor,
        *,
        time_cos_sin: tuple[Tensor, Tensor] | None = None,
        band_cos_sin: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Updates the tokens ``x`` [batch, frames, bands, dim]."""
        batch, frames, bands, _ = x.shape
        if can_use_triton(x) and time_cos_sin is not None and band_cos_sin is not None:
            xt = x.transpose(1, 2).flatten(0, 1)
            xt, dt = self.time(xt, time_rotary, cos_sin=time_cos_sin, skip_post_norm=True)
            xb, xb_norm = triton_residual_rmsnorm_transpose_rmsnorm(
                xt, dt, self.time.norm.weight, self.band.attention.norm.weight, batch, bands, frames, self.time.norm.eps
            )
            xb = self.band(xb, band_rotary, pre_normed=xb_norm, cos_sin=band_cos_sin)
            return xb.unflatten(0, (batch, frames))

        x = self.time(x.transpose(1, 2).flatten(0, 1), time_rotary)
        x = x.unflatten(0, (batch, bands)).transpose(1, 2)
        x = self.band(x.flatten(0, 1), band_rotary)
        return x.unflatten(0, (batch, frames))

    def _forward_fused(
        self,
        xt: Tensor,
        xt_norm: Tensor | None,
        batch: int,
        frames: int,
        bands: int,
        time_rotary: Tensor,
        band_rotary: Tensor,
        time_cos_sin: tuple[Tensor, Tensor],
        band_cos_sin: tuple[Tensor, Tensor],
        adapter_res: Tensor,
        next_time_norm_weight: Tensor | None,
        *,
        transpose_for_next: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """Fused Triton path keeping tensors pre-transposed and pre-normalized across adjacent layers."""
        time_ff_out = self.time.feed_forward[3]
        band_ff_out = self.band.feed_forward[3]
        use_rc = can_use_row_complete_mm(
            xt, self.time.attention.out.weight
        ) and (time_ff_out.weight.shape[1] % 64 == 0)

        if use_rc:
            xt, ht = self.time(
                xt, time_rotary, pre_normed=xt_norm, cos_sin=time_cos_sin, return_ffn_hidden=True
            )
            xb, xb_norm = triton_row_complete_ffn_out_transpose_rmsnorm(
                ht,
                time_ff_out.weight,
                time_ff_out.bias,
                xt,
                self.time.norm.weight,
                self.band.attention.norm.weight,
                batch,
                bands,
                frames,
                self.time.norm.eps,
            )
            xb, hb = self.band(
                xb, band_rotary, pre_normed=xb_norm, cos_sin=band_cos_sin, return_ffn_hidden=True
            )
            return triton_row_complete_ffn_out_add_adapter_transpose(
                hb,
                band_ff_out.weight,
                band_ff_out.bias,
                xb,
                self.band.norm.weight,
                adapter_res,
                next_time_norm_weight,
                batch,
                frames,
                bands,
                self.band.norm.eps,
                do_transpose=transpose_for_next,
            )

        xt, dt = self.time(xt, time_rotary, pre_normed=xt_norm, cos_sin=time_cos_sin, skip_post_norm=True)
        xb, xb_norm = triton_residual_rmsnorm_transpose_rmsnorm(
            xt, dt, self.time.norm.weight, self.band.attention.norm.weight, batch, bands, frames, self.time.norm.eps
        )
        xb, db = self.band(xb, band_rotary, pre_normed=xb_norm, cos_sin=band_cos_sin, skip_post_norm=True)
        return triton_residual_rmsnorm_add_adapter_transpose(
            xb,
            db,
            self.band.norm.weight,
            adapter_res,
            next_time_norm_weight,
            batch,
            frames,
            bands,
            self.band.norm.eps,
            do_transpose=transpose_for_next,
        )


class Downsample(nn.Module):
    """Halves the frame rate of band tokens."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=5, stride=2, padding=2, groups=dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = rms_norm(dim)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, bands, _ = x.shape
        x = self.conv(x.permute(0, 2, 3, 1).flatten(0, 1)).transpose(1, 2)
        x = F.silu(self.norm(self.proj(x)))
        return x.unflatten(0, (batch, bands)).transpose(1, 2)


class Upsample(nn.Module):
    """Doubles the frame rate of band tokens and adds a projection of ``skip``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        following = torch.cat((x[:, 1:], x[:, -1:]), dim=1)
        x = torch.stack((x, (x + following) / 2), dim=2).flatten(1, 2)
        return x[:, : skip.shape[1]] + self.proj(skip)


class SpectralAttention(nn.Module):
    """Learned queries attending over the frequency axis, followed by a gated feed-forward layer."""

    def __init__(self, dim: int, heads: int, queries: int, keys: int) -> None:
        super().__init__()
        self.heads = heads
        self.queries = nn.Parameter(torch.zeros(heads, queries, dim // heads))
        self.bias = nn.Parameter(torch.zeros(heads, queries, keys))
        self.norm = rms_norm(dim, eps=1e-6)
        self.key_value = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.feed_forward_norm = rms_norm(dim, eps=1e-6)
        self.feed_forward_in = nn.Linear(dim, 4 * dim)
        self.feed_forward_out = nn.Linear(2 * dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        """Maps ``x`` [batch, frames, keys, dim] to [batch, frames, queries, dim]."""
        batch, frames, _, _ = x.shape
        use_triton = can_use_triton(x)
        x_norm = triton_rmsnorm(x, self.norm.weight, self.norm.eps) if use_triton else self.norm(x)
        key_value = self.key_value(x_norm).flatten(0, 1).unflatten(-1, (self.heads, 2, -1))
        k, v = key_value.permute(3, 0, 2, 1, 4)
        q = self.queries.expand(batch * frames, -1, -1, -1)
        x = _sdpa_with_bias(q, k, v, self.bias.unsqueeze(0))
        x = self.out(x.transpose(1, 2).flatten(-2)).unflatten(0, (batch, frames))

        if use_triton:
            ff_normed = triton_rmsnorm(x, self.feed_forward_norm.weight, self.feed_forward_norm.eps)
            return x + self.feed_forward_out(triton_swiglu(self.feed_forward_in(ff_normed), gate_first=False))

        value, gate = self.feed_forward_in(self.feed_forward_norm(x)).chunk(2, dim=-1)
        return x + self.feed_forward_out(value * F.silu(gate))


class SpectralEncoder(nn.Module):
    """Compresses the frequency bins of each spectrogram frame into band tokens."""

    def __init__(self, config: SeparatorConfig, channels: int) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(channels, dim, kernel_size=3, padding=1)
        self.norm_in = rms_norm(dim, eps=1e-6)
        self.attention = SpectralAttention(dim, config.spectral_heads, queries=config.bands, keys=N_FREQS)
        self.conv_out = nn.Conv2d(dim, config.dim, kernel_size=3, padding=1)
        self.norm_out = rms_norm(config.dim, eps=1e-6)

    def forward(self, spectrum: Tensor) -> Tensor:
        """Maps ``spectrum`` [batch, channels, frames, freqs] to [batch, frames, bands, dim]."""
        use_cl = spectrum.is_cuda and spectrum.dtype in (torch.bfloat16, torch.float16)
        if use_cl:
            if not self.conv_in.weight.is_contiguous(memory_format=torch.channels_last):
                self.conv_in.weight.data = self.conv_in.weight.data.to(memory_format=torch.channels_last)
                self.conv_out.weight.data = self.conv_out.weight.data.to(memory_format=torch.channels_last)
            spectrum = spectrum.to(memory_format=torch.channels_last)
        use_triton = can_use_triton(spectrum)
        h = self.conv_in(spectrum).permute(0, 2, 3, 1)
        x = triton_rmsnorm(h, self.norm_in.weight, self.norm_in.eps) if use_triton else self.norm_in(h)
        x = self.attention(x).permute(0, 3, 1, 2)
        h_out = self.conv_out(x).permute(0, 2, 3, 1)
        return triton_rmsnorm(h_out, self.norm_out.weight, self.norm_out.eps) if use_triton else self.norm_out(h_out)


class SpectralDecoder(nn.Module):
    """Expands band tokens into the frequency bins of each spectrogram frame."""

    def __init__(self, config: SeparatorConfig, channels: int) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(config.dim, dim, kernel_size=3, padding=1)
        self.attention = SpectralAttention(dim, config.spectral_heads, queries=N_FREQS, keys=config.bands)
        self.conv_out = nn.Conv2d(dim, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Maps ``x`` [batch, frames, bands, dim] to [batch, channels, frames, freqs]."""
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            if not self.conv_in.weight.is_contiguous(memory_format=torch.channels_last):
                self.conv_in.weight.data = self.conv_in.weight.data.to(memory_format=torch.channels_last)
                self.conv_out.weight.data = self.conv_out.weight.data.to(memory_format=torch.channels_last)
        x = self.conv_in(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.conv_out(self.attention(x).permute(0, 3, 1, 2))


class Adapter(nn.Module):
    """Projects encoder features to a residual that is added to every band of a frame."""

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.layer_weight = nn.Parameter(torch.zeros(config.feature_layers, config.feature_dim))
        self.layer_bias = nn.Parameter(torch.zeros(config.feature_dim))
        self.proj_in = nn.Linear(config.feature_dim, config.dim)
        self.proj_out = nn.Linear(config.dim, config.dim)
        self.conv = nn.Conv1d(config.dim, config.dim, kernel_size=3, padding=1, groups=config.dim)

    def forward(self, features: Tensor) -> Tensor:
        """Maps ``features`` [batch, frames, layers, feature_dim] to [batch, frames, 1, dim]."""
        x = (features * self.layer_weight).sum(2) + self.layer_bias
        x = self.proj_out(F.gelu(self.proj_in(x)))
        return self.conv(x.transpose(1, 2)).transpose(1, 2).unsqueeze(2)


class Separator(nn.Module):
    """Separates chunks of a stereo mixture, given the encoder's features.

    A separator with refinement passes works on estimates of the stems and of the rest
    of the mixture. It starts from equal shares of the mixture, and every pass maps the
    current estimates to better ones that again add up to the mixture.
    """

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.config = config
        iterative = config.refinement_passes > 0
        self.outputs = config.stems + 1 if iterative else config.stems
        self.inputs = self.outputs if iterative else 1
        channels = 2 * CHANNELS * self.inputs  # real and imaginary parts
        self.encoder = SpectralEncoder(config, channels)
        self.decoder = SpectralDecoder(config, channels * self.outputs)
        self.pass_embedding = nn.Parameter(torch.zeros(config.refinement_passes, config.dim)) if iterative else None
        self.adapters = nn.ModuleList(Adapter(config) for _ in range(len(config.strides) + 1))
        self.layers = nn.ModuleList(AxialLayer(config) for _ in config.strides)
        levels = int(math.log2(max(config.strides)))
        self.downsample = nn.ModuleList(Downsample(config.dim) for _ in range(levels))
        self.upsample = nn.ModuleList(Upsample(config.dim) for _ in range(levels))

    def forward(self, mixture: Tensor, features: Tensor, passes: int = 1) -> Tensor:
        """Separates ``mixture`` [batch, channels, samples] into [batch, stems, channels, samples].

        ``features`` [batch, frames, layers, feature_dim] may end before the mixture does.
        ``passes`` sets the refinement passes of an iterative separator.
        """
        strides = (1, *self.config.strides)
        residuals = [adapter(features[:, ::stride]) for adapter, stride in zip(self.adapters, strides)]
        mixture = mixture.unsqueeze(1)
        if self.pass_embedding is None:
            return self._estimate(mixture, residuals)

        estimates = (mixture / self.outputs).expand(-1, self.outputs, -1, -1)
        for step in range(passes):
            embedding = self.pass_embedding[min(step, len(self.pass_embedding) - 1)]
            estimates = self._estimate(estimates, residuals, embedding)
            estimates = estimates + (mixture - estimates.sum(1, keepdim=True)) / self.outputs
        return estimates[:, : self.config.stems]

    def _estimate(self, sources: Tensor, residuals: list[Tensor], embedding: Tensor | None = None) -> Tensor:
        """Masks ``sources`` [batch, inputs, channels, samples] into [batch, outputs, channels, samples]."""
        batch, inputs, channels, samples = sources.shape
        window = _hann_window(N_FFT, sources.device)
        spectrum = torch.stft(sources.flatten(0, 2), N_FFT, HOP_LENGTH, window=window, return_complex=True)
        spectrum = spectrum.transpose(1, 2).unflatten(0, (batch, inputs, channels))

        x = torch.view_as_real(spectrum).movedim(-1, 3).flatten(1, 3)
        masks = self._transform(x.to(residuals[0].dtype), residuals, embedding).float()
        real, imaginary = masks.unflatten(1, (2, self.outputs, inputs, channels)).unbind(1)
        spectrum = (torch.complex(real, imaginary) * spectrum.unsqueeze(1)).sum(2)

        spectrum = spectrum.flatten(0, 2).transpose(1, 2)
        estimates = torch.istft(spectrum, N_FFT, HOP_LENGTH, window=window, length=samples)
        return estimates.unflatten(0, (batch, self.outputs, channels))

    def _transform(self, spectrum: Tensor, residuals: list[Tensor], embedding: Tensor | None) -> Tensor:
        """Predicts masks from ``spectrum`` [batch, channels, frames, freqs]."""
        x = self.encoder(spectrum)
        if embedding is not None:
            x = x + embedding
        x = _add_residual(x, residuals[0])
        band_rotary = _rotary(self.config.bands, x.device)
        use_triton = can_use_triton(x) and not any(
            bool(layer._forward_pre_hooks) or bool(layer._forward_hooks) for layer in self.layers
        )
        band_cos_sin = _rotary_cos_sin(self.config.bands, x.device) if use_triton else None
        skips: list[Tensor] = []
        stride = 1
        n_layers = len(self.layers)
        # When fused across same-stride layers, xt holds [B*bands, frames, dim] and xt_norm is pre-normalized.
        xt: Tensor | None = None
        xt_norm: Tensor | None = None
        for idx, (layer, next_stride, residual) in enumerate(zip(self.layers, self.config.strides, residuals[1:])):
            if next_stride > stride:
                skips.append(x)
                x = self.downsample[len(skips) - 1](x)
                xt = None
                xt_norm = None
            elif next_stride < stride:
                skip = skips.pop()
                x = self.upsample[len(skips)](x, skip)
                xt = None
                xt_norm = None
            stride = next_stride

            if use_triton:
                if xt is None:
                    batch, frames, bands, _ = x.shape
                    xt = x.transpose(1, 2).flatten(0, 1)
                    xt_norm = None
                else:
                    batch = spectrum.shape[0]
                    bands = self.config.bands
                    frames = xt.shape[1]
                same_stride_next = (idx + 1 < n_layers) and (self.config.strides[idx + 1] == stride)
                next_w = self.layers[idx + 1].time.attention.norm.weight if same_stride_next else None
                time_rot = _rotary(frames, x.device)
                time_cs = _rotary_cos_sin(frames, x.device)
                out, out_norm = layer._forward_fused(
                    xt,
                    xt_norm,
                    batch,
                    frames,
                    bands,
                    time_rot,
                    band_rotary,
                    time_cs,
                    band_cos_sin,
                    residual,
                    next_w,
                    transpose_for_next=same_stride_next,
                )
                if same_stride_next:
                    xt, xt_norm = out, out_norm
                else:
                    x = out
                    xt, xt_norm = None, None
            else:
                x = layer(x, _rotary(x.shape[1], x.device), band_rotary)
                x = _add_residual(x, residual)
        return self.decoder(x)


def _add_residual(x: Tensor, residual: Tensor) -> Tensor:
    """Adds ``residual`` to the first frames of ``x``; the remaining ones have no encoder features."""
    return x + F.pad(residual, (0, 0, 0, 0, 0, x.shape[1] - residual.shape[1]))


@lru_cache(maxsize=16)
def _hann_window(n_fft: int, device: torch.device) -> Tensor:
    return torch.hann_window(n_fft, device=device)


@lru_cache(maxsize=32)
def _rotary(length: int, device: torch.device) -> Tensor:
    frequencies = 10000 ** (-torch.arange(0, HEAD_DIM, 2, device=device) / HEAD_DIM)
    return rotary_embedding(torch.outer(torch.arange(length, device=device), frequencies))


@lru_cache(maxsize=32)
def _rotary_cos_sin(length: int, device: torch.device) -> tuple[Tensor, Tensor]:
    rot = _rotary(length, device)
    return rot.real.contiguous(), rot.imag.contiguous()
