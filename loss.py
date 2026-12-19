"""Loss functions and evaluation helpers for LapFM:
  - DiceEval: differentiable soft Dice score used as ground-truth target for the Dice confidence head (Eq. 9).
  - HierarchicalConsistencyLoss: L_HC between parent predictions and the pixel-wise union of
    child predictions (Eq. 8), with an optional containment formulation.
  - LapFMLoss: combined objective L_seg + lambda_conf * L_conf + lambda_1 * L_HC (Eq. 10).
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceCELoss
from monai.networks import one_hot
from monai.utils import LossReduction
from torch.nn.modules.loss import _Loss


class DiceEval(_Loss):
    """Per-sample soft Dice score (returns values in [0, 1] for Eq. 9 confidence MSE supervision)."""

    def __init__(
        self,
        include_background: bool = True,
        to_onehot_y: bool = False,
        sigmoid: bool = False,
        softmax: bool = False,
        other_act: Callable | None = None,
        squared_pred: bool = False,
        jaccard: bool = False,
        reduction: LossReduction | str = LossReduction.NONE,
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
        batch: bool = False,
        weight: Sequence[float] | float | int | torch.Tensor | None = None,
    ) -> None:
        super().__init__(reduction=LossReduction(reduction).value)
        if other_act is not None and not callable(other_act):
            raise TypeError(f"other_act must be None or callable but is {type(other_act).__name__}.")
        if int(sigmoid) + int(softmax) + int(other_act is not None) > 1:
            raise ValueError("At most one of sigmoid, softmax, or other_act can be specified.")
        self.include_background = include_background
        self.to_onehot_y = to_onehot_y
        self.sigmoid = sigmoid
        self.softmax = softmax
        self.other_act = other_act
        self.squared_pred = squared_pred
        self.jaccard = jaccard
        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)
        self.batch = batch
        weight = torch.as_tensor(weight) if weight is not None else None
        self.register_buffer("class_weight", weight)
        self.class_weight: None | torch.Tensor

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.sigmoid:
            input = torch.sigmoid(input)
        n_pred_ch = input.shape[1]
        if self.softmax:
            if n_pred_ch > 1:
                input = torch.softmax(input, 1)
        if self.other_act is not None:
            input = self.other_act(input)
        if self.to_onehot_y and n_pred_ch > 1:
            target = one_hot(target, num_classes=n_pred_ch)
        if not self.include_background and n_pred_ch > 1:
            target = target[:, 1:]
            input = input[:, 1:]
        if target.shape != input.shape:
            raise AssertionError(f"Target shape {target.shape} != input shape {input.shape}")

        reduce_axis = torch.arange(2, len(input.shape)).tolist()
        if self.batch:
            reduce_axis = [0] + reduce_axis

        intersection = torch.sum(target * input, dim=reduce_axis)
        if self.squared_pred:
            ground_o = torch.sum(target**2, dim=reduce_axis)
            pred_o = torch.sum(input**2, dim=reduce_axis)
        else:
            ground_o = torch.sum(target, dim=reduce_axis)
            pred_o = torch.sum(input, dim=reduce_axis)

        denominator = ground_o + pred_o
        if self.jaccard:
            denominator = 2.0 * (denominator - intersection)

        dice = (2.0 * intersection + self.smooth_nr) / (denominator + self.smooth_dr)
        return dice


class HierarchicalConsistencyLoss(nn.Module):
    """Hierarchical consistency loss L_HC between a parent node i and its child concepts C(i).

    Two modes are provided:

    ``mode="paper"`` (Eq. 8 of the manuscript)::

        L_HC = E_{u ~ y_i^l} [ log y_i^l(u) - log max_{j in C(i)} y_j^{l+1}(u) ]

    The expectation over pixels u is weighted by the parent probability y_i^l(u), and the
    pixel-wise maximum over children gives the union of child predictions. The parent
    prediction serves as the reference (stop-gradient), so the term encourages the union of
    child predictions to cover the parent region. During per-child training, the predictions
    of the sibling concepts can be passed as ``sibling_probs`` to form the full union.

    ``mode="containment"`` (preliminary formulation, kept for reference)::

        single child:  L_HC = mean_u ReLU(y_child(u) - y_parent(u))^2
        multi child:   L_HC = mean_u (y_parent(u) - max_j y_j(u))^2
    """

    def __init__(self, mode: str = "paper", eps: float = 1e-6):
        super().__init__()
        if mode not in ("paper", "containment"):
            raise ValueError(f"Unknown L_HC mode: {mode}")
        self.mode = mode
        self.eps = eps

    def forward(
        self,
        child_logits: torch.Tensor,
        parent_logits_or_mask: torch.Tensor,
        parent_is_logits: bool = True,
        multi_child: bool = False,
        sibling_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        child_probs = torch.sigmoid(child_logits.float())
        parent_probs = (
            torch.sigmoid(parent_logits_or_mask.float())
            if parent_is_logits
            else parent_logits_or_mask.float().clamp(0.0, 1.0)
        )
        if parent_probs.shape[-2:] != child_probs.shape[-2:]:
            parent_probs = F.interpolate(
                parent_probs, size=child_probs.shape[-2:], mode="bilinear", align_corners=False
            )

        if self.mode == "paper":
            # Pixel-wise union of child predictions: max_{j in C(i)} y_j^{l+1}(u)
            union = child_probs.max(dim=1, keepdim=True).values
            if sibling_probs is not None:
                sib = sibling_probs.float().detach()
                if sib.shape[-2:] != union.shape[-2:]:
                    sib = F.interpolate(sib, size=union.shape[-2:], mode="bilinear", align_corners=False)
                union = torch.maximum(union, sib.max(dim=1, keepdim=True).values)
            parent_ref = parent_probs.detach()
            term = torch.log(parent_ref.clamp_min(self.eps)) - torch.log(union.clamp_min(self.eps))
            weight = parent_ref
            dims = tuple(range(1, term.ndim))
            per_sample = (weight * term).sum(dim=dims) / weight.sum(dim=dims).clamp_min(self.eps)
            return per_sample.mean()

        # Containment formulation
        if multi_child or child_probs.shape[1] > 1:
            child_union = child_probs.max(dim=1, keepdim=True).values
            return F.mse_loss(child_union, parent_probs)
        violation = F.relu(child_probs - parent_probs.detach())
        return torch.mean(violation ** 2)


class LapFMLoss(nn.Module):
    """Combined LapFM training objective (Eq. 10 of the manuscript):

        L_total = L_seg(pred_mask, gt_mask)
                + lambda_conf * MSE(pred_conf, actual_dice)     [Eq. 9]
                + lambda_1    * L_HC(pred_child, pred_parent)   [Eq. 8]
    """

    def __init__(self, lambda_1: float = 0.5, lambda_conf: float = 1.0, hc_mode: str = "paper"):
        super().__init__()
        self.lambda_1 = float(lambda_1)
        self.lambda_conf = float(lambda_conf)
        self.seg_loss = DiceCELoss(include_background=False, to_onehot_y=False, softmax=False, sigmoid=True)
        self.dice_eval = DiceEval(include_background=False, to_onehot_y=False, softmax=False, sigmoid=True)
        self.mse_loss = nn.MSELoss()
        self.hc_loss = HierarchicalConsistencyLoss(mode=hc_mode)

    def forward(
        self,
        pred_mask: torch.Tensor,
        gt_mask: torch.Tensor,
        pred_conf: torch.Tensor,
        parent_ref: torch.Tensor | None = None,
        parent_is_logits: bool = True,
        multi_child: bool = False,
        supervise_conf: bool = True,
        sibling_probs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        l_seg = self.seg_loss(pred_mask, gt_mask)
        actual_dice = self.dice_eval(pred_mask.detach(), gt_mask)
        if supervise_conf:
            l_conf = self.mse_loss(pred_conf.float().view_as(actual_dice), actual_dice.float())
        else:
            l_conf = pred_mask.new_zeros(())

        if parent_ref is not None and self.lambda_1 > 0.0:
            l_hc = self.hc_loss(
                pred_mask,
                parent_ref,
                parent_is_logits=parent_is_logits,
                multi_child=multi_child,
                sibling_probs=sibling_probs,
            )
        else:
            l_hc = pred_mask.new_zeros(())

        total = l_seg + self.lambda_conf * l_conf + self.lambda_1 * l_hc
        return {
            "total": total,
            "seg": l_seg,
            "conf": l_conf,
            "hc": l_hc,
            "dice": actual_dice.mean(),
        }
