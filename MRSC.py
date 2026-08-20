from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


def box_center_size(boxes: torch.Tensor, eps: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert normalized xyxy boxes to center and size."""
    center = 0.5 * (boxes[..., 0:2] + boxes[..., 2:4])
    size = (boxes[..., 2:4] - boxes[..., 0:2]).clamp_min(eps)
    return center, size


def ciou_similarity(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Complete-IoU similarity for normalized xyxy boxes.

    Args:
        pred_boxes: Predicted boxes with shape [..., 4].
        target_boxes: Target boxes with shape [..., 4].
        eps: Numerical-stability constant.

    Returns:
        CIoU similarity with shape [..., 1].
    """
    pred_lt = pred_boxes[..., 0:2]
    pred_rb = pred_boxes[..., 2:4]
    target_lt = target_boxes[..., 0:2]
    target_rb = target_boxes[..., 2:4]

    inter_lt = torch.maximum(pred_lt, target_lt)
    inter_rb = torch.minimum(pred_rb, target_rb)
    inter_wh = (inter_rb - inter_lt).clamp_min(0.0)
    inter_area = inter_wh[..., 0:1] * inter_wh[..., 1:2]

    _, pred_wh = box_center_size(pred_boxes, eps=eps)
    _, target_wh = box_center_size(target_boxes, eps=eps)
    pred_area = pred_wh[..., 0:1] * pred_wh[..., 1:2]
    target_area = target_wh[..., 0:1] * target_wh[..., 1:2]
    union_area = pred_area + target_area - inter_area + eps
    iou = inter_area / union_area

    pred_center, _ = box_center_size(pred_boxes, eps=eps)
    target_center, _ = box_center_size(target_boxes, eps=eps)
    center_distance_square = (pred_center - target_center).square().sum(dim=-1, keepdim=True)

    enclosing_lt = torch.minimum(pred_lt, target_lt)
    enclosing_rb = torch.maximum(pred_rb, target_rb)
    enclosing_wh = (enclosing_rb - enclosing_lt).clamp_min(eps)
    enclosing_diagonal_square = enclosing_wh.square().sum(dim=-1, keepdim=True) + eps

    v = (4.0 / torch.pi**2) * torch.square(
        torch.atan(target_wh[..., 0:1] / target_wh[..., 1:2])
        - torch.atan(pred_wh[..., 0:1] / pred_wh[..., 1:2])
    )
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    return iou - center_distance_square / enclosing_diagonal_square - alpha * v


def normalized_target_scale(target_boxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute s_i = sqrt(w_i * h_i) for normalized xyxy target boxes.

    Args:
        target_boxes: Target boxes with shape [..., 4].
        eps: Numerical-stability constant.
    """
    _, target_wh = box_center_size(target_boxes, eps=eps)
    return torch.sqrt((target_wh[..., 0:1] * target_wh[..., 1:2]).clamp_min(eps))


def mrsc_mixture_weight(
    target_boxes: torch.Tensor,
    scale_ref: float,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Compute lambda_i = sigmoid(-s_i / s_ref).

    The coefficient is in (0, 0.5), so CIoU remains the dominant
    localization term while smaller targets receive more NWD supervision.
    """
    if scale_ref <= 0.0:
        raise ValueError("scale_ref must be positive.")

    target_scale = normalized_target_scale(target_boxes, eps=eps)
    return torch.sigmoid(-target_scale / scale_ref)


def nwd_similarity(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    scale_ref: float,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Normalized Wasserstein Distance similarity for normalized xyxy boxes.

    This follows the Gaussian box representation used in the paper:
    center distance plus one quarter of width-height distance.
    """
    if scale_ref <= 0.0:
        raise ValueError("scale_ref must be positive.")

    pred_center, pred_wh = box_center_size(pred_boxes, eps=eps)
    target_center, target_wh = box_center_size(target_boxes, eps=eps)

    center_distance_square = (pred_center - target_center).square().sum(dim=-1, keepdim=True)
    size_distance_square = 0.25 * (pred_wh - target_wh).square().sum(dim=-1, keepdim=True)
    wasserstein_distance = torch.sqrt(center_distance_square + size_distance_square + eps)

    return torch.exp(-wasserstein_distance / scale_ref).clamp(min=0.0, max=1.0)


def mrsc_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    scale_ref: float,
    sample_weight: torch.Tensor | None = None,
    reduction: Literal["none", "mean", "sum"] = "mean",
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Median-Referenced Scale-Conditioned localization loss.

    Args:
        pred_boxes: Predicted boxes in normalized xyxy format, shape [..., 4].
        target_boxes: Target boxes in normalized xyxy format, shape [..., 4].
        scale_ref: Dataset median of sqrt(normalized_width * normalized_height).
        sample_weight: Optional positive-sample weights broadcastable to [..., 1].
        reduction: "none", "mean", or "sum".
        eps: Numerical-stability constant.

    Returns:
        L_MRSC = (1 - lambda) * (1 - CIoU) + lambda * (1 - S_NWD).
    """
    ciou = ciou_similarity(pred_boxes, target_boxes, eps=eps)
    nwd = nwd_similarity(pred_boxes, target_boxes, scale_ref=scale_ref, eps=eps)
    mixture_weight = mrsc_mixture_weight(target_boxes, scale_ref=scale_ref, eps=eps)

    loss = (1.0 - mixture_weight) * (1.0 - ciou) + mixture_weight * (1.0 - nwd)

    if sample_weight is not None:
        loss = loss * sample_weight

    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        if sample_weight is not None:
            return loss.sum() / sample_weight.sum().clamp_min(eps)
        return loss.mean()
    raise ValueError(f"Unsupported reduction: {reduction}")


class MRSCLoss(nn.Module):
    """nn.Module wrapper for the MRSC localization loss."""

    def __init__(self, scale_ref: float, reduction: Literal["none", "mean", "sum"] = "mean", eps: float = 1e-7):
        super().__init__()
        if scale_ref <= 0.0:
            raise ValueError("scale_ref must be positive.")
        self.scale_ref = float(scale_ref)
        self.reduction = reduction
        self.eps = eps

    def forward(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return mrsc_loss(
            pred_boxes=pred_boxes,
            target_boxes=target_boxes,
            scale_ref=self.scale_ref,
            sample_weight=sample_weight,
            reduction=self.reduction,
            eps=self.eps,
        )
