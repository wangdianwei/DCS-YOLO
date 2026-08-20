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


class DetailReliability(nn.Module):
    """Response-statistics-guided reliability for the residual-detail branch."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden_channels = max(channels // reduction, 16)

        self.spatial_predictor = nn.Conv2d(
            2, 1, kernel_size=3, stride=1, padding=1, bias=True
        )
        self.channel_predictor = nn.Sequential(
            nn.Conv2d(channels * 2, hidden_channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True),
        )

        nn.init.zeros_(self.spatial_predictor.weight)
        nn.init.zeros_(self.spatial_predictor.bias)
        nn.init.zeros_(self.channel_predictor[-1].weight)
        nn.init.zeros_(self.channel_predictor[-1].bias)

    def forward(self, detail_response: torch.Tensor) -> torch.Tensor:
        detail_abs = torch.abs(detail_response)

        spatial_mean = torch.mean(detail_abs, dim=1, keepdim=True)
        spatial_rms = torch.sqrt(
            torch.mean(detail_response.float().square(), dim=1, keepdim=True) + 1e-6
        ).to(detail_response.dtype)
        spatial_descriptor = torch.cat([spatial_mean, spatial_rms], dim=1)

        channel_mean = torch.mean(detail_abs, dim=(2, 3), keepdim=True)
        channel_rms = torch.sqrt(
            torch.mean(detail_response.float().square(), dim=(2, 3), keepdim=True)
            + 1e-6
        ).to(detail_response.dtype)
        channel_descriptor = torch.cat([channel_mean, channel_rms], dim=1)

        spatial_logit = self.spatial_predictor(spatial_descriptor)
        channel_logit = self.channel_predictor(channel_descriptor)
        return 2.0 * torch.sigmoid(spatial_logit + channel_logit)


class DPDS(nn.Module):
    """
    Detail-Preserving Downsampling module.

    The module builds four complementary half-resolution responses:
    anti-aliased contextual, max-response, Haar-LL structural, and
    regulated residual-detail branches.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        detail_scale_init: float = 0.25,
        shortcut_scale_init: float = 0.25,
        reduction: int = 16,
    ):
        super().__init__()
        if not 0.0 < detail_scale_init < 1.0:
            raise ValueError("detail_scale_init must be in (0, 1).")
        if not 0.0 < shortcut_scale_init < 1.0:
            raise ValueError("shortcut_scale_init must be in (0, 1).")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")

        self.out_channels = out_channels

        blur = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ) / 16.0
        self.register_buffer("blur_kernel", blur.view(1, 1, 3, 3), persistent=False)

        haar_ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        self.register_buffer(
            "haar_ll_kernel", haar_ll.view(1, 1, 2, 2), persistent=False
        )

        self.context_branch = ConvBNAct(
            in_channels, out_channels, kernel_size=3, stride=2, padding=1
        )
        self.max_branch = nn.Sequential(
            ConvBNAct(in_channels, out_channels, kernel_size=1),
            ConvBNAct(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=out_channels,
            ),
        )
        self.haar_ll_branch = nn.Sequential(
            ConvBNAct(in_channels, out_channels, kernel_size=1),
            ConvBNAct(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=out_channels,
            ),
        )
        self.detail_branch = nn.Sequential(
            ConvBNAct(in_channels, out_channels, kernel_size=1),
            ConvBNAct(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=out_channels,
                act=False,
            ),
        )

        self.detail_reliability = DetailReliability(out_channels, reduction=reduction)
        self.detail_scale_logit = nn.Parameter(_logit(detail_scale_init))

        hidden_channels = max(out_channels // reduction, 16)
        self.branch_gate = nn.Sequential(
            nn.Conv2d(out_channels * 4, hidden_channels, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels * 4, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.branch_gate[-1].weight)
        nn.init.zeros_(self.branch_gate[-1].bias)

        self.fusion = ConvBNAct(out_channels * 4, out_channels, kernel_size=1)
        self.shortcut_projection = ConvBNAct(
            in_channels, out_channels, kernel_size=1, act=False
        )
        self.shortcut_scale_logit = nn.Parameter(_logit(shortcut_scale_init))
        self.output_projection = ConvBNAct(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )

    @staticmethod
    def _pad_to_even(x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        pad_h = height % 2
        pad_w = width % 2
        if pad_h == 0 and pad_w == 0:
            return x
        return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    def _gaussian_blur(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.blur_kernel.to(device=x.device, dtype=x.dtype)
        weight = weight.repeat(x.shape[1], 1, 1, 1)
        return F.conv2d(x, weight, stride=1, padding=1, groups=x.shape[1])

    def _haar_ll_downsample(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.haar_ll_kernel.to(device=x.device, dtype=x.dtype)
        weight = weight.repeat(x.shape[1], 1, 1, 1)
        return F.conv2d(x, weight, stride=2, padding=0, groups=x.shape[1])

    @staticmethod
    def _branch_descriptor(response: torch.Tensor) -> torch.Tensor:
        mean_abs = torch.mean(torch.abs(response), dim=(2, 3), keepdim=True)
        rms = torch.sqrt(
            torch.mean(response.float().square(), dim=(2, 3), keepdim=True) + 1e-6
        ).to(response.dtype)
        return 0.5 * (mean_abs + rms)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad_to_even(x)
        smoothed = self._gaussian_blur(x)

        context_response = self.context_branch(smoothed)
        max_response = self.max_branch(F.max_pool2d(x, kernel_size=2, stride=2))
        haar_ll_response = self.haar_ll_branch(self._haar_ll_downsample(x))

        residual_detail = x - smoothed
        detail_response = self.detail_branch(residual_detail)
        detail_gate = self.detail_reliability(detail_response)
        detail_scale = torch.sigmoid(self.detail_scale_logit)
        regulated_detail = detail_response * detail_gate * detail_scale

        branch_descriptor = torch.cat(
            [
                self._branch_descriptor(context_response),
                self._branch_descriptor(max_response),
                self._branch_descriptor(haar_ll_response),
                self._branch_descriptor(regulated_detail),
            ],
            dim=1,
        )
        branch_gate = self.branch_gate(branch_descriptor)
        branch_gate = branch_gate.view(-1, 4, self.out_channels, 1, 1)
        branch_gate = 2.0 * torch.sigmoid(branch_gate)

        gated_context = context_response * branch_gate[:, 0]
        gated_max = max_response * branch_gate[:, 1]
        gated_haar_ll = haar_ll_response * branch_gate[:, 2]
        gated_detail = regulated_detail * branch_gate[:, 3]

        fused_response = self.fusion(
            torch.cat([gated_context, gated_max, gated_haar_ll, gated_detail], dim=1)
        )

        shortcut = F.avg_pool2d(x, kernel_size=2, stride=2)
        shortcut = self.shortcut_projection(shortcut)
        shortcut_scale = torch.sigmoid(self.shortcut_scale_logit)

        return self.output_projection(fused_response + shortcut_scale * shortcut)
