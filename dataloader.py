"""Datasets and dataloaders for LapFM (LapBench-114K & GynSurg)."""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

import albumentations as A
import cv2
import numpy as np
import torch
from skimage import io
from torch.utils.data import Dataset

try:
    from albumentations.pytorch import ToTensorV2 as _ToTensor
except ImportError:
    from albumentations.pytorch.transforms import ToTensor as _ToTensor


def build_default_transforms(img_size: int = 1024, is_train: bool = False) -> A.Compose:
    ops = [A.Resize(img_size, img_size)]
    if is_train:
        ops.extend([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
        ])
    ops.extend([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        _ToTensor(),
    ])
    return A.Compose(ops, additional_targets={"parent_mask": "mask"})


def _mask_to_float_tensor(mask) -> torch.Tensor:
    if isinstance(mask, torch.Tensor):
        t = mask.float()
    else:
        t = torch.from_numpy(np.asarray(mask)).float()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.max() > 1.0:
        t = (t > 127.5).float()
    return t


class SurgLoaderP(Dataset):
    """Dataset loader for parent-level segmentation (P1: Anatomy, P2: Tissue, P3: Instrument).

    Reads 4-channel LCH mask arrays ``(H, W, 4)`` where channel 0 stores parent IDs (1..3)
    and channels 1..3 store child IDs per branch.
    """

    def __init__(
        self,
        parent_cls: int,
        sub_cls: int,
        frame_ids: Sequence[str],
        transforms: Optional[A.Compose] = None,
        data_root: str = "dataset",
        img_size: int = 1024,
        is_pseudo: Optional[Sequence[bool]] = None,
    ):
        self.data_root = data_root
        self.parent_cls = int(parent_cls)
        self.sub_cls = int(sub_cls)
        self.frame_ids = list(frame_ids)
        self.is_pseudo = list(is_pseudo) if is_pseudo is not None else [False] * len(self.frame_ids)
        self.transforms = transforms or build_default_transforms(img_size=img_size, is_train=False)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int):
        image_id = self.frame_ids[idx]
        image_path = os.path.join(self.data_root, "image", f"{image_id}.png")
        mask_path = os.path.join(self.data_root, "npy", f"{image_id}.npy")

        img = io.imread(image_path)[:, :, :3].astype(np.uint8)
        mask_map = np.load(mask_path).astype(np.uint8)

        parent_mask = (mask_map[:, :, 0] == self.parent_cls).astype(np.uint8) * 255
        aug = self.transforms(image=img, mask=parent_mask)
        return {
            "image_id": image_id,
            "image": aug["image"].float(),
            "mask": _mask_to_float_tensor(aug["mask"]),
            "is_pseudo": bool(self.is_pseudo[idx]),
        }


class SurgLoaderChild(Dataset):
    """Dataset loader for child-level segmentation.

    Returns both the target child binary mask (``mask``) and its parent binary mask
    (``parent_mask``) so that Eq. 8 hierarchical consistency loss can be computed cleanly.
    """

    def __init__(
        self,
        parent_cls: int,
        sub_cls: int,
        frame_ids: Sequence[str],
        transforms: Optional[A.Compose] = None,
        data_root: str = "dataset",
        img_size: int = 1024,
        is_pseudo: Optional[Sequence[bool]] = None,
    ):
        self.data_root = data_root
        self.parent_cls = int(parent_cls)
        self.sub_cls = int(sub_cls)
        self.frame_ids = list(frame_ids)
        self.is_pseudo = list(is_pseudo) if is_pseudo is not None else [False] * len(self.frame_ids)
        self.transforms = transforms or build_default_transforms(img_size=img_size, is_train=False)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int):
        image_id = self.frame_ids[idx]
        image_path = os.path.join(self.data_root, "image", f"{image_id}.png")
        mask_path = os.path.join(self.data_root, "npy", f"{image_id}.npy")

        img = io.imread(image_path)[:, :, :3].astype(np.uint8)
        mask_map = np.load(mask_path).astype(np.uint8)

        child_mask = (mask_map[:, :, self.parent_cls] == self.sub_cls).astype(np.uint8) * 255
        parent_mask = (mask_map[:, :, 0] == self.parent_cls).astype(np.uint8) * 255

        aug = self.transforms(image=img, mask=child_mask, parent_mask=parent_mask)
        return {
            "image_id": image_id,
            "image": aug["image"].float(),
            "mask": _mask_to_float_tensor(aug["mask"]),
            "parent_mask": _mask_to_float_tensor(aug["parent_mask"]),
            "is_pseudo": bool(self.is_pseudo[idx]),
        }


# Backward-compatible alias
SurgLoaderOne = SurgLoaderChild


class SurgLoaderZeroShot(Dataset):
    """Dataset loader for the external GynSurg dataset (seen and unseen categories)."""

    def __init__(
        self,
        parent_cls: int,
        sub_cls: int,
        frame_ids: Sequence[str],
        transforms: Optional[A.Compose] = None,
        data_root: str = "zeroshot_data",
        img_size: int = 1024,
    ):
        self.data_root = data_root
        self.parent_cls = int(parent_cls)
        self.sub_cls = int(sub_cls)
        self.frame_ids = list(frame_ids)
        self.transforms = transforms or build_default_transforms(img_size=img_size, is_train=False)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int):
        image_id = self.frame_ids[idx]
        image_path = os.path.join(self.data_root, "image", f"{image_id}.png")
        mask_path = os.path.join(self.data_root, "npy", f"{image_id}.npy")

        img = io.imread(image_path)[:, :, :3].astype(np.uint8)
        mask_map = np.load(mask_path).astype(np.uint8)
        target_mask = (mask_map[:, :, self.parent_cls] == self.sub_cls).astype(np.uint8) * 255

        aug = self.transforms(image=img, mask=target_mask)
        return {
            "image_id": image_id,
            "image": aug["image"].float(),
            "mask": _mask_to_float_tensor(aug["mask"]),
        }


class UnlabeledImageDataset(Dataset):
    """Dataset loader for unlabeled surgical frames during Confidence-driven Evolving Labeling."""

    def __init__(self, image_paths: Sequence[str], img_size: int = 1024):
        self.image_paths = list(image_paths)
        self.transforms = build_default_transforms(img_size=img_size, is_train=False)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        p = self.image_paths[idx]
        image_id = os.path.splitext(os.path.basename(p))[0]
        img = io.imread(p)[:, :, :3].astype(np.uint8)
        orig_h, orig_w = img.shape[:2]
        aug = self.transforms(image=img)
        return {
            "image_id": image_id,
            "image": aug["image"].float(),
            "orig_size": (orig_h, orig_w),
        }
