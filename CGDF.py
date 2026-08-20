import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logit(value: float) -> torch.Tensor:
    value = min(max(value, 1e-6), 1.0 - 1e-6)
    return torch.tensor(math.log(value / (1.0 - value)), dtype=torch.float32)


class ConvBNAct(nn.Module):
    """Convolution-BatchNorm-SiLU block used as CBS in the paper."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        act: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthwiseConvBNAct(nn.Module):
    """Depthwise 3x3 CBS block."""

    def __init__(self, channels: int, act: bool = True):
        super().__init__()
        self.block = ConvBNAct(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            act=act,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CGDF(nn.Module):
    """
    Consistency-Guided Detail Fusion module.

    Inputs are [x_high, x_low], where x_high is the upsampled high-level
    feature and x_low is the low-level feature with the same spatial size.
    """

    def __init__(
        self,
        high_channels: int,
        low_channels: int,
        out_channels: int,
        keep_min: float = 0.25,
        keep_max: float = 0.75,
        reduction: int = 4,
        detail_scale_init: float = 0.25,
        low_residual_init: float = 0.40,
    ):
        super().__init__()
        if not 0.0 <= keep_min < keep_max <= 1.0:
            raise ValueError("keep_min and keep_max must satisfy 0 <= min < max <= 1.")
        if not 0.0 < detail_scale_init < 1.0:
            raise ValueError("detail_scale_init must be in (0, 1).")
        if not 0.0 < low_residual_init < 1.0:
            raise ValueError("low_residual_init must be in (0, 1).")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")

        self.keep_min = keep_min
        self.keep_max = keep_max
        hidden_channels = max(out_channels // reduction, 16)

        self.high_projection = ConvBNAct(high_channels, out_channels, kernel_size=1)
        self.low_projection = ConvBNAct(low_channels, out_channels, kernel_size=1)

        self.low_detail_refinement = DepthwiseConvBNAct(out_channels, act=True)
        self.detail_scale_logit = nn.Parameter(_logit(detail_scale_init))

        self.relation_reduce = ConvBNAct(out_channels * 3, hidden_channels, kernel_size=1)
        self.relation_depthwise = DepthwiseConvBNAct(hidden_channels, act=True)
        self.relation_out = ConvBNAct(
            hidden_channels, out_channels, kernel_size=1, act=False
        )
        self.adaptation_scale_logit = nn.Parameter(_logit(0.10))

        self.spatial_modulation = nn.Sequential(
            ConvBNAct(out_channels * 3, hidden_channels, kernel_size=1),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Sigmoid(),
        )

        self.channel_retention = nn.Sequential(
            nn.Conv2d(out_channels * 3, hidden_channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.fusion = ConvBNAct(
            out_channels * 2, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.high_residual_logit = nn.Parameter(_logit(0.80))
        self.low_residual_logit = nn.Parameter(_logit(low_residual_init))

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x_high, x_low = x

        high_feature = self.high_projection(x_high)
        low_feature = self.low_projection(x_low)

        detail_scale = torch.sigmoid(self.detail_scale_logit)
        refined_low = low_feature + detail_scale * self.low_detail_refinement(low_feature)

        relation_descriptor = torch.cat(
            [high_feature, refined_low, torch.abs(high_feature - refined_low)], dim=1
        )
        adaptation = self.relation_out(
            self.relation_depthwise(self.relation_reduce(relation_descriptor))
        )
        adaptation_scale = torch.sigmoid(self.adaptation_scale_logit)
        adapted_high = high_feature + adaptation_scale * adaptation

        modulation_descriptor = torch.cat(
            [adapted_high, refined_low, torch.abs(adapted_high - refined_low)], dim=1
        )
        spatial_gate = self.spatial_modulation(modulation_descriptor)

        channel_descriptor = (
            F.adaptive_avg_pool2d(modulation_descriptor, output_size=1)
            + F.adaptive_max_pool2d(modulation_descriptor, output_size=1)
        )
        channel_keep = self.channel_retention(channel_descriptor)
        channel_keep = self.keep_min + (self.keep_max - self.keep_min) * channel_keep

        low_factor = channel_keep + (1.0 - channel_keep) * spatial_gate
        bounded_low = refined_low * low_factor

        fused_feature = self.fusion(torch.cat([adapted_high, bounded_low], dim=1))
        high_residual = torch.sigmoid(self.high_residual_logit)
        low_residual = torch.sigmoid(self.low_residual_logit)

        return fused_feature + high_residual * adapted_high + low_residual * bounded_low
