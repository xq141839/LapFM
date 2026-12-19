#!/usr/bin/env python
"""Stage 1: train the parent-level decoding of LapFM (P1: Anatomy, P2: Tissue, P3: Instrument).

  - Training and validation frames of the five human-annotated datasets (CholecSeg8k, Dresden,
    EndoScapes, M2caiSeg, AutoLaparoT3) are strictly separated, and test frames are never used.
  - Pseudo-labeled frames are optionally added to the training set only (--include_pseudo).
  - The checkpoint is selected by the validation Dice.
  - AdamW (lr=1e-4, weight_decay=0.01), ExponentialLR (gamma=0.98), effective batch size 16,
    200 epochs and 1024x1024 inputs, following Section 4.1.2.
  - L_HC (Eq. 8) involves child predictions and is therefore activated in the child stage
    (train_child.py) with the coefficient lambda_1 of Eq. 10.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import List, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
from torch import optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import SurgLoaderP, build_default_transforms
from loss import LapFMLoss
from model import UniLapSeg
from sam2.build_sam import build_sam2

HUMAN_SOURCES = [
    "cholecseg8k",
    "dresden",
    "endo2023",
    "m2caiseg",
    "autolaparo_t3",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_parent_splits(
    splits_dir: str,
    seg_channel: int,
    include_pseudo: bool = False,
) -> Tuple[List[str], List[bool], List[str]]:
    """Load strictly separated train and validation frame IDs across all 5 human datasets."""
    ch_key = f"channel_{seg_channel}"
    train_ids: List[str] = []
    train_is_pseudo: List[bool] = []
    valid_ids: List[str] = []
    test_ids: List[str] = []

    for src in HUMAN_SOURCES:
        fp = os.path.join(splits_dir, f"channel_specific_meta_{src}_split.json")
        with open(fp, "r") as f:
            meta = json.load(f)
        entry = meta.get(ch_key, {})
        tr = list(dict.fromkeys(entry.get("train_frame_ids", [])))
        va = list(dict.fromkeys(entry.get("valid_frame_ids", [])))
        train_ids.extend(tr)
        train_is_pseudo.extend([False] * len(tr))
        valid_ids.extend(va)
        test_ids.extend(entry.get("test_frame_ids", []))

    if include_pseudo:
        pseudo_fp = os.path.join(splits_dir, "channel_specific_meta_pseudo_split.json")
        with open(pseudo_fp, "r") as f:
            pmeta = json.load(f)
        p_tr = list(dict.fromkeys(pmeta.get(ch_key, {}).get("train_frame_ids", [])))
        train_ids.extend(p_tr)
        train_is_pseudo.extend([True] * len(p_tr))

    valid_ids = list(dict.fromkeys(valid_ids))
    check_no_overlap(train_ids, valid_ids, test_ids)
    return train_ids, train_is_pseudo, valid_ids


def check_no_overlap(train_ids: List[str], valid_ids: List[str], test_ids: List[str]) -> None:
    """Assert that the training, validation and test partitions share no frames."""
    tr, va, te = set(train_ids), set(valid_ids), set(test_ids)
    for name, inter in (("train/valid", tr & va), ("train/test", tr & te), ("valid/test", va & te)):
        assert len(inter) == 0, f"Overlapping {name} frames detected: {len(inter)}"


@torch.no_grad()
def evaluate_validation(
    model: UniLapSeg,
    val_loader: DataLoader,
    criterion: LapFMLoss,
    seg_channel: int,
    device: torch.device,
) -> dict:
    model.eval()
    losses, seg_losses, conf_losses, dices = [], [], [], []
    for batch in val_loader:
        img = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_mask, pred_conf = model(x=img, p_cls=seg_channel, c_cls=0)
            out = criterion(pred_mask, mask, pred_conf, parent_ref=None, supervise_conf=True)
        losses.append(float(out["total"].item()))
        seg_losses.append(float(out["seg"].item()))
        conf_losses.append(float(out["conf"].item()))
        dices.append(float(out["dice"].item()))
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "seg": float(np.mean(seg_losses)) if seg_losses else 0.0,
        "conf": float(np.mean(conf_losses)) if conf_losses else 0.0,
        "dice": float(np.mean(dices)) if dices else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LapFM parent-level concept branch.")
    parser.add_argument("--seg_channel", type=int, required=True, choices=[1, 2, 3],
                        help="Parent branch ID (1: Anatomy, 2: Tissue, 3: Instrument)")
    parser.add_argument("--data_root", type=str, default="dataset")
    parser.add_argument("--splits_dir", type=str, default="splits")
    parser.add_argument("--include_pseudo", action="store_true",
                        help="Include deduplicated pseudo-labeled training frames (H+P)")
    parser.add_argument("--conf_human_only", action="store_true",
                        help="Supervise Eq. 9 confidence head strictly on human-annotated samples")
    parser.add_argument("--batch", type=int, default=4, help="Per-step batch size")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps (effective batch size = batch x grad_accum = 16)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lr_gamma", type=float, default=0.98)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--lambda_1", type=float, default=0.5,
                        help="Coefficient lambda_1 of L_HC (Eq. 10); used in the child stage")
    parser.add_argument("--lambda_conf", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--pretrain_weight", type=str, default="pretrains/sam2_hiera_large.pt")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional checkpoint to resume from")
    parser.add_argument("--output_dir", type=str, default="checkpoints/parent")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    train_ids, train_is_pseudo, valid_ids = load_parent_splits(
        args.splits_dir, args.seg_channel, include_pseudo=args.include_pseudo
    )
    print(f"[Parent P{args.seg_channel}] train={len(train_ids)} (pseudo={sum(train_is_pseudo)}), "
          f"valid={len(valid_ids)}, effective batch={args.batch * args.grad_accum}")

    train_ds = SurgLoaderP(
        args.seg_channel, 0, train_ids,
        transforms=build_default_transforms(1024, is_train=True),
        data_root=args.data_root,
        is_pseudo=train_is_pseudo,
    )
    valid_ds = SurgLoaderP(
        args.seg_channel, 0, valid_ids,
        transforms=build_default_transforms(1024, is_train=False),
        data_root=args.data_root,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, drop_last=len(train_ds) >= args.batch,
        num_workers=args.num_workers, pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    hydra.core.global_hydra.GlobalHydra.instance().clear()
    hydra.initialize_config_module("sam2_configs", version_base="1.2")
    model = UniLapSeg(build_sam2("sam2_hiera_l.yaml", args.pretrain_weight, mode="train"))
    if args.checkpoint and os.path.isfile(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=True)
        print(f"Loaded checkpoint: {args.checkpoint}")
    model = model.to(device)

    # Freeze backbone; enable only parent-branch adapters & parent mask decoder parameters
    for p in model.parameters():
        p.requires_grad = False
    tag = f"train_p{args.seg_channel}"
    for n, p in model.model.image_encoder.named_parameters():
        if tag in n:
            p.requires_grad = True
    for n, p in model.model.sam_mask_decoder.named_parameters():
        if tag in n:
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable / 1e6:.2f}M / {total / 1e6:.2f}M ({100.0 * trainable / total:.2f}%)")

    # Stage 1 (parent only): L_HC requires child predictions and is activated in train_child.py
    criterion = LapFMLoss(lambda_1=0.0, lambda_conf=args.lambda_conf)
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
    )
    scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_gamma)

    best_val_dice = -1.0
    best_path = os.path.join(args.output_dir, f"lapfm_parent_p{args.seg_channel}_best.pth")
    history = []

    for epoch in range(1, args.epoch + 1):
        t0 = time.time()
        model.train()
        tr_losses, tr_dices = [], []
        step_idx = 0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"[P{args.seg_channel}] Epoch {epoch}/{args.epoch}")
        for batch in pbar:
            img = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            is_pseudo_b = batch["is_pseudo"]
            supervise_conf = not (args.conf_human_only and all(bool(x) for x in is_pseudo_b))

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_mask, pred_conf = model(x=img, p_cls=args.seg_channel, c_cls=0)
                out = criterion(pred_mask, mask, pred_conf, parent_ref=None, supervise_conf=supervise_conf)
                loss = out["total"]

            (loss / args.grad_accum).backward()
            step_idx += 1
            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            tr_losses.append(float(loss.item()))
            tr_dices.append(float(out["dice"].item()))
            pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{out['dice'].item():.4f}")

        scheduler.step()
        val_metrics = evaluate_validation(model, valid_loader, criterion, args.seg_channel, device)
        elapsed = time.time() - t0
        rec = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(tr_losses)), 5),
            "train_dice": round(float(np.mean(tr_dices)), 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_dice": round(val_metrics["dice"], 5),
            "lr": scheduler.get_last_lr()[0],
            "sec": round(elapsed, 1),
        }
        history.append(rec)
        print(
            f"[P{args.seg_channel}] ep {epoch:02d}/{args.epoch} | "
            f"tr_loss={rec['train_loss']:.4f} tr_dice={rec['train_dice']:.4f} | "
            f"val_loss={rec['val_loss']:.4f} val_dice={rec['val_dice']:.4f} | "
            f"best={max(best_val_dice, rec['val_dice']):.4f} ({elapsed:.1f}s)"
        )

        # Checkpoint selection strictly by validation Dice
        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            torch.save(model.state_dict(), best_path)

    pd.DataFrame(history).to_csv(
        os.path.join(args.output_dir, f"history_parent_p{args.seg_channel}.csv"), index=False
    )
    print(f"Finished P{args.seg_channel}. Best val_dice={best_val_dice:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
