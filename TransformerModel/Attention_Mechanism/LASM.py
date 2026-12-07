from __future__ import annotations

import math
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d


Size2T = Union[int, Tuple[int, int]]


def autopad(
    kernel_size: Size2T,
    padding: Optional[Size2T] = None,
    dilation: Size2T = 1,
) -> Tuple[int, int]:
    """Return symmetric padding that preserves H/W when stride is one."""
    if padding is not None:
        return _pair(padding)
    kernel_size = _pair(kernel_size)
    dilation = _pair(dilation)
    return tuple(
        d * (k - 1) // 2 for k, d in zip(kernel_size, dilation)
    )


class LayerNorm2d(nn.Module):
    """LayerNorm over channels at every spatial position."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = channels
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"LayerNorm2d expected [B, {self.channels}, H, W], "
                f"got {tuple(x.shape)}"
            )
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(
            x, (self.channels,), self.weight, self.bias, self.eps
        )
        return x.permute(0, 3, 1, 2).contiguous()


class ECA2d(nn.Module):
    """Lightweight channel selection for multi-label visual features."""

    def __init__(self, channels: int, kernel_size: Optional[int] = None) -> None:
        super().__init__()
        if kernel_size is None:
            estimate = int(abs((math.log2(channels) + 1.0) / 2.0))
            kernel_size = max(3, estimate if estimate % 2 else estimate + 1)
        if kernel_size % 2 == 0:
            raise ValueError("ECA kernel_size must be odd")
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        scale = self.pool(x).flatten(2).transpose(1, 2)  # [B, 1, C]
        scale = self.conv(scale).transpose(1, 2).unsqueeze(-1)
        return x * scale.sigmoid()


class DCNv2(nn.Module):
    """Modulated deformable convolution with bounded offsets.

    Differences from the original snippet:
      * supports grouped convolution correctly;
      * uses the stable torchvision Python API instead of torch.ops;
      * keeps offset prediction consistent with dilation and stride;
      * bounds offsets with tanh to stabilize fine-tuning;
      * uses a lightweight depthwise offset stem;
      * marks the final offset layer so MetaFormer initialization can skip it.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Size2T = 3,
        stride: Size2T = 1,
        padding: Optional[Size2T] = None,
        groups: int = 1,
        dilation: Size2T = 1,
        deformable_groups: int = 1,
        bias: bool = True,
        max_offset: Optional[float] = 2.0,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        act_layer: Optional[Callable[[], nn.Module]] = nn.SiLU,
    ) -> None:
        super().__init__()
        if in_channels % groups != 0:
            raise ValueError("in_channels must be divisible by groups")
        if out_channels % groups != 0:
            raise ValueError("out_channels must be divisible by groups")
        if in_channels % deformable_groups != 0:
            raise ValueError(
                "in_channels must be divisible by deformable_groups"
            )
        if max_offset is not None and max_offset <= 0:
            raise ValueError("max_offset must be positive or None")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.dilation = _pair(dilation)
        self.padding = autopad(kernel_size, padding, dilation)
        self.groups = groups
        self.deformable_groups = deformable_groups
        self.max_offset = max_offset

        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                in_channels // groups,
                self.kernel_size[0],
                self.kernel_size[1],
            )
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

        # A local depthwise stem provides edge/texture context cheaply before
        # predicting offsets and modulation masks.
        self.offset_stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            LayerNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )

        kh, kw = self.kernel_size
        offset_channels = 2 * deformable_groups * kh * kw
        mask_channels = deformable_groups * kh * kw
        self.offset_mask = nn.Conv2d(
            in_channels,
            offset_channels + mask_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=True,
        )
        # MetaFormer._init_weights should leave this layer at zero so that
        # initial offsets are zero and initial masks are 0.5.
        self.offset_mask._skip_metaformer_init = True

        self.norm = (
            norm_layer(out_channels) if norm_layer is not None else nn.Identity()
        )
        self.act = act_layer() if act_layer is not None else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = (
                self.in_channels
                * self.kernel_size[0]
                * self.kernel_size[1]
                // self.groups
            )
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        self.reset_offset_parameters()

    def reset_offset_parameters(self) -> None:
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"DCNv2 expected [B, {self.in_channels}, H, W], "
                f"got {tuple(x.shape)}"
            )

        offset_mask = self.offset_mask(self.offset_stem(x))
        kh, kw = self.kernel_size
        offset_channels = 2 * self.deformable_groups * kh * kw
        offset, mask_logits = torch.split(
            offset_mask,
            [offset_channels, self.deformable_groups * kh * kw],
            dim=1,
        )

        if self.max_offset is not None:
            offset = torch.tanh(offset) * self.max_offset
        mask = torch.sigmoid(mask_logits)

        x = deform_conv2d(
            input=x,
            offset=offset,
            weight=self.weight,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            mask=mask,
        )
        return self.act(self.norm(x))


class StageDCNEnhancer(nn.Module):
    """Pretrained-friendly local residual enhancement for one DFFormer stage."""

    def __init__(
        self,
        dim: int,
        conv_groups: int = 1,
        deformable_groups: int = 1,
        max_offset: float = 2.0,
        layer_scale_init: float = 1e-3,
        feature_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.pre_norm = LayerNorm2d(dim)
        self.dcn = DCNv2(
            dim,
            dim,
            kernel_size=3,
            stride=1,
            padding=None,
            groups=conv_groups,
            deformable_groups=deformable_groups,
            max_offset=max_offset,
            norm_layer=LayerNorm2d,
            act_layer=nn.SiLU,
        )
        # Grouped DCN handles geometry; 1x1 convolution restores full channel
        # communication before channel selection.
        self.channel_mix = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.channel_attn = ECA2d(dim)
        self.feature_drop = (
            nn.Dropout2d(feature_drop) if feature_drop > 0 else nn.Identity()
        )
        self.layer_scale = nn.Parameter(
            torch.full((1, dim, 1, 1), float(layer_scale_init))
        )

    def reset_offset_parameters(self) -> None:
        self.dcn.reset_offset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.pre_norm(x)
        x = self.dcn(x)
        x = self.channel_mix(x)
        x = self.channel_attn(x)
        x = self.feature_drop(x)
        return residual + self.layer_scale * x
