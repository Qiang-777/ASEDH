"""Stable DCNv2 local enhancement for four-stage DFFormer backbones.

The module uses torchvision's public ``deform_conv2d`` API and is designed
for channels-first tensors [B, C, H, W].  ``StageDCNEnhancer`` wraps DCNv2
in a small LayerScale residual branch so that an ImageNet-pretrained
DFFormer is only weakly perturbed at the start of fine-tuning.
"""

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


# def build_dfformer_s18_dcn_stages() -> nn.ModuleList:
#     """Recommended once-per-stage local enhancers for [64,128,320,512]."""
#     dims = (64, 128, 320, 512)
#     conv_groups = (1, 2, 5, 8)
#     deformable_groups = (1, 2, 4, 8)
#     max_offsets = (1.25, 1.75, 1.75, 1.0)
#     layer_scales = (1e-3, 1e-3, 5e-4, 5e-4)
#
#     return nn.ModuleList(
#         [
#             StageDCNEnhancer(
#                 dim=dim,
#                 conv_groups=conv_group,
#                 deformable_groups=deform_group,
#                 max_offset=max_offset,
#                 layer_scale_init=layer_scale,
#             )
#             for dim, conv_group, deform_group, max_offset, layer_scale in zip(
#                 dims,
#                 conv_groups,
#                 deformable_groups,
#                 max_offsets,
#                 layer_scales,
#             )
#         ]
#     )


# if __name__ == "__main__":
#     # 1. 随机种子与设备
#     torch.manual_seed(2026)
#     device = torch.device(
#         "cuda:0" if torch.cuda.is_available() else "cpu"
#     )
#     print(f"运行设备：{device}")
#
#     # 2. 四阶段配置
#     # 通道数、空间大小、卷积分组、偏移分组、偏移上限、LayerScale初值
#     configs = (
#         (64, 56, 1, 1, 1.25, 1e-3),
#         (128, 28, 2, 2, 1.75, 1e-3),
#         (320, 14, 5, 4, 1.75, 5e-4),
#         (512, 7, 8, 8, 1.0, 5e-4),
#     )
#
#     total_parameters = 0
#
#     for stage, config in enumerate(configs, start=1):
#         channels, size, groups, deform_groups, radius, scale = config
#
#         model = StageDCNEnhancer(
#             dim=channels,
#             conv_groups=groups,
#             deformable_groups=deform_groups,
#             max_offset=radius,
#             layer_scale_init=scale,
#             feature_drop=0.0,
#         ).to(device)
#         model.train()
#
#         parameter_count = sum(p.numel() for p in model.parameters())
#         total_parameters += parameter_count
#         print(f"\nStage {stage}：参数量 {parameter_count:,}")
#
#         # 模拟 NCHW 特征，不是原始 RGB 图像
#         x = torch.randn(
#             2, channels, size, size,
#             device=device,
#             requires_grad=True,
#         )
#
#         # 仅用于测试参数更新流程，不是正式训练的优化器建议
#         optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
#
#         # 3. 检查两步前向、反向与参数更新
#         for step in range(1, 3):
#             optimizer.zero_grad(set_to_none=True)
#             x.grad = None
#
#             y = model(x)
#
#             assert y.shape == x.shape, "输入输出形状不一致"
#             assert torch.isfinite(y).all().item(), "输出存在 NaN 或 Inf"
#
#             # 模拟损失，不是检索任务的训练损失
#             loss = y.square().mean()
#             loss.backward()
#
#             assert x.grad is not None, "输入没有梯度"
#             assert torch.isfinite(x.grad).all().item(), (
#                 "输入梯度存在 NaN 或 Inf"
#             )
#
#             for name, parameter in model.named_parameters():
#                 if parameter.requires_grad:
#                     assert parameter.grad is not None, f"{name} 没有梯度"
#                     assert torch.isfinite(parameter.grad).all().item(), (
#                         f"{name} 的梯度存在 NaN 或 Inf"
#                     )
#
#             optimizer.step()
#
#             print(
#                 f"  第 {step} 步：{tuple(x.shape)} → {tuple(y.shape)}，"
#                 f"模拟损失={loss.item():.6f}，前向/反向检查通过"
#             )
#
#     print(f"\n四阶段新增模块总参数量：{total_parameters:,}")
#     print("模块检查完成；未运行完整 DFFormer 或检索 mAP 评估。")
#
