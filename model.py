"""LapFM (UniLapSeg): Laparoscopic Segmentation Foundation Model via Hierarchical Concept Evolving Learning.

Wraps the SAM2 Hiera-L backbone equipped with concept-specific adapters, parent-specific
feature enhancement, two-level conditional mask decoding, and Dice confidence tokens.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sam2.modeling.sam2_base import SAM2Base
from sam2.utils.transforms import SAM2Transforms

# Canonical LCH (L=2) taxonomy on LapBench-114K.
# Code-side indices are kept unchanged for checkpoint compatibility (adapter tags ``train_c{k}_``).
LCH_PARENTS: Dict[int, str] = {
    1: "Anatomy",
    2: "Tissue",
    3: "Instrument",
}

# Mapping from parent branch id -> list of (code_concept_id, dataset_channel_value, concept_name)
LCH_CHILDREN: Dict[int, List[Tuple[int, int, str]]] = {
    1: [
        (1, 1, "Liver"),
        (2, 2, "Gallbladder"),
        (3, 3, "Pancreas"),
        (4, 4, "Spleen"),
        (5, 5, "Stomach"),
        (6, 6, "Small Intestine"),
        (7, 7, "Artery"),
        (8, 8, "Vein"),
        (9, 9, "Uterus"),
        (10, 10, "Gastrointestinal Tract"),
        (11, 11, "Abdominal Wall"),
    ],
    2: [
        (12, 1, "Fat"),
        (13, 2, "Blood"),
    ],
    3: [
        (14, 1, "Grasper"),
        (15, 2, "Hook"),
        (16, 3, "Scissor"),
        (17, 4, "Irrigator"),
        (18, 5, "Bipolar"),
        (19, 6, "Specimen Bag"),
        (20, 7, "Clipper"),
    ],
}

# Code concept id -> concept id used in the manuscript (C1..C20 in Tables 2-6 and Table 9).
PAPER_CONCEPT_ID: Dict[int, int] = {
    1: 6,    # Liver
    2: 4,    # Gallbladder
    3: 5,    # Pancreas
    4: 3,    # Spleen
    5: 11,   # Stomach
    6: 1,    # Small Intestine
    7: 8,    # Artery
    8: 9,    # Vein
    9: 2,    # Uterus
    10: 7,   # Gastrointestinal Tract
    11: 10,  # Abdominal Wall
    12: 13,  # Fat
    13: 12,  # Blood
    14: 16,  # Grasper
    15: 19,  # Hook
    16: 17,  # Scissor
    17: 20,  # Irrigator
    18: 14,  # Bipolar
    19: 18,  # Specimen Bag
    20: 15,  # Clipper
}
CODE_CONCEPT_ID: Dict[int, int] = {v: k for k, v in PAPER_CONCEPT_ID.items()}
CONCEPT_NAME: Dict[int, str] = {g: name for children in LCH_CHILDREN.values() for g, _, name in children}


def concept_tag(p_cls: int, code_c: int) -> str:
    """Return the manuscript tag of a node, e.g. ``P1`` for a parent or ``C2 (Uterus)`` for a child."""
    if code_c == 0:
        return f"P{p_cls}"
    return f"C{PAPER_CONCEPT_ID[code_c]}"


def concept_label(p_cls: int, code_c: int) -> str:
    if code_c == 0:
        return f"P{p_cls} ({LCH_PARENTS[p_cls]})"
    return f"C{PAPER_CONCEPT_ID[code_c]} ({CONCEPT_NAME[code_c]})"


class UniLapSeg(nn.Module):
    """LapFM model (class name ``UniLapSeg`` preserved for checkpoint state_dict compatibility)."""

    def __init__(self, sam_model: SAM2Base, dim: int = 24, img_size: int = 1024):
        super().__init__()
        self.img_size = img_size
        self._transforms = SAM2Transforms(
            resolution=img_size,
            mask_threshold=0.0,
            max_hole_area=0.0,
            max_sprinkle_area=0.0,
        )
        self.model = sam_model
        self._features = None
        self._bb_feat_sizes = [
            (256, 256),
            (128, 128),
            (64, 64),
        ]

    def _prep_prompts(
        self,
        point_coords: Optional[torch.Tensor],
        point_labels: Optional[torch.Tensor],
        box: Optional[torch.Tensor],
        mask_logits: Optional[torch.Tensor],
        normalize_coords: bool,
        device: torch.device,
    ):
        unnorm_coords, labels, unnorm_box, mask_input = None, None, None, None
        if point_coords is not None:
            assert point_labels is not None, "point_labels must be supplied if point_coords is supplied."
            point_coords = torch.as_tensor(point_coords, dtype=torch.float, device=device)
            unnorm_coords = self._transforms.transform_coords(
                point_coords, normalize=normalize_coords, orig_hw=(self.img_size, self.img_size)
            )
            labels = torch.as_tensor(point_labels, dtype=torch.int, device=device)
            if unnorm_coords.ndim == 2:
                unnorm_coords, labels = unnorm_coords[None, ...], labels[None, ...]
        if box is not None:
            box = torch.as_tensor(box, dtype=torch.float, device=device)
            unnorm_box = self._transforms.transform_boxes(
                box, normalize=normalize_coords, orig_hw=(self.img_size, self.img_size)
            )
        if mask_logits is not None:
            mask_input = torch.as_tensor(mask_logits, dtype=torch.float, device=device)
            if mask_input.ndim == 3:
                mask_input = mask_input[None, :, :, :]
        return mask_input, unnorm_coords, labels, unnorm_box

    def _predict(
        self,
        point_coords: Optional[torch.Tensor],
        point_labels: Optional[torch.Tensor],
        boxes: Optional[torch.Tensor] = None,
        mask_input: Optional[torch.Tensor] = None,
        multimask_output: bool = False,
        return_ori_size: bool = True,
        img_idx: int = -1,
        p_cls: int = 0,
        c_cls: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        concat_points = (point_coords, point_labels) if point_coords is not None else None
        if boxes is not None:
            box_coords = boxes.reshape(-1, 2, 2)
            box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=boxes.device).repeat(boxes.size(0), 1)
            if concat_points is not None:
                concat_points = (
                    torch.cat([box_coords, concat_points[0]], dim=1),
                    torch.cat([box_labels, concat_points[1]], dim=1),
                )
            else:
                concat_points = (box_coords, box_labels)

        sparse_embeddings, dense_embeddings = self.model.sam_prompt_encoder(
            points=concat_points,
            boxes=None,
            masks=mask_input,
            image_embedding=self._features["image_embed"][img_idx].unsqueeze(0),
            c_cls=c_cls,
        )

        batched_mode = concat_points is not None and concat_points[0].shape[0] > 1
        high_res_features = [
            feat_level[img_idx].unsqueeze(0) for feat_level in self._features["high_res_feats"]
        ]
        low_res_masks, conf_pred = self.model.sam_mask_decoder(
            image_embeddings=self._features["image_embed"][img_idx].unsqueeze(0),
            image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
            repeat_image=batched_mode,
            high_res_features=high_res_features,
            p_cls=p_cls,
            c_cls=c_cls,
        )

        if return_ori_size:
            masks = F.interpolate(
                low_res_masks, (self.img_size, self.img_size), mode="bilinear", align_corners=False
            )
        else:
            masks = low_res_masks
        return masks, conf_pred

    def forward(
        self,
        x: torch.Tensor,
        p_cls: int = 1,
        c_cls: int = 0,
        return_parent: bool = False,
    ):
        """Forward pass for either a parent node (``c_cls == 0``) or a child node (``c_cls > 0``).

        Args:
            x: Input RGB batch of shape ``(B, 3, 1024, 1024)``.
            p_cls: Parent concept branch ID (1: Anatomy, 2: Tissue, 3: Instrument).
            c_cls: Child concept ID (0 for parent-only decoding; 1..20 for child decoding).
            return_parent: If True and ``c_cls != 0``, also returns upsampled parent mask logits
                ``(B, 1, 1024, 1024)`` for computing the hierarchical consistency loss (Eq. 8).

        Returns:
            ``(masks, conf_scores)`` by default, or ``(masks, conf_scores, parent_masks)`` when
            ``return_parent=True`` and ``c_cls != 0``.
        """
        batch_size = x.shape[0]
        backbone_out = self.model.forward_image(x, p_cls=p_cls, c_cls=c_cls)
        _, vision_feats, _, _ = self.model._prepare_backbone_features(backbone_out)
        vision_feats[-1] = vision_feats[-1] + self.model.no_mem_embed

        feats = [
            feat.permute(1, 2, 0).view(batch_size, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
        ][::-1]
        self._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}

        outputs_mask, all_confs, parent_masks_out = [], [], []
        for img_idx in range(batch_size):
            mask_input, unnorm_coords, labels, unnorm_box = self._prep_prompts(
                None, None, None, None, normalize_coords=True, device=x.device
            )

            parent_masks_low, parent_conf = self._predict(
                unnorm_coords,
                labels,
                unnorm_box,
                mask_input,
                multimask_output=False,
                return_ori_size=(c_cls == 0),
                img_idx=img_idx,
                p_cls=p_cls,
                c_cls=0,
            )

            if c_cls != 0:
                child_masks, child_conf = self._predict(
                    unnorm_coords,
                    labels,
                    unnorm_box,
                    parent_masks_low,
                    multimask_output=False,
                    return_ori_size=True,
                    img_idx=img_idx,
                    p_cls=0,
                    c_cls=c_cls,
                )
                outputs_mask.append(child_masks.squeeze(0))
                all_confs.append(child_conf.squeeze(0))
                if return_parent:
                    pm_up = F.interpolate(
                        parent_masks_low,
                        (self.img_size, self.img_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                    parent_masks_out.append(pm_up.squeeze(0))
            else:
                outputs_mask.append(parent_masks_low.squeeze(0))
                all_confs.append(parent_conf.squeeze(0))

        masks_t = torch.stack(outputs_mask, dim=0)
        confs_t = torch.stack(all_confs, dim=0)
        if return_parent and c_cls != 0:
            return masks_t, confs_t, torch.stack(parent_masks_out, dim=0)
        return masks_t, confs_t


# Public alias matching the manuscript name
LapFM = UniLapSeg
