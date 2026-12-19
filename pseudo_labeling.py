#!/usr/bin/env python
"""Confidence-driven Evolving Labeling (Section 3.3 of the manuscript).

Generates pseudo-labels on unlabeled laparoscopic frames (Cholec80, CholecT50, Endoscapes-CVS201)
with a trained LapFM checkpoint, selects reliable masks by the predicted Dice confidence, assembles
the 4-channel LCH arrays ``[parent, anatomy_child, tissue_child, instrument_child]``, and writes the
frame lists used for training only (never for validation or testing).

Selection modes (--select_mode):
  - ``topk`` (default, Section 3.3): all predicted masks are ranked by their Dice confidence, and the
    top ``--top_ratio`` (t = 70%) are kept as high-confidence pseudo-labels; the remaining masks are
    treated as low-confidence seeds for the next iteration. Requires two passes over the images.
  - ``threshold``: masks whose confidence exceeds ``--conf_threshold`` are kept (single pass).

Overlapping regions (--overlap_by):
  - ``confidence`` (default, Section 3.3): each pixel takes the label of the retained mask with the
    highest confidence score.
  - ``probability``: each pixel takes the label with the highest predicted probability.

One call performs one iteration. The full procedure (3 iterations) alternates this script with
re-training on the human-annotated data plus the retained pseudo-labels (--include_pseudo).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from typing import Dict, List, Optional, Set, Tuple

import hydra
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import UnlabeledImageDataset
from model import LCH_CHILDREN, LCH_PARENTS, UniLapSeg, concept_tag
from sam2.build_sam import build_sam2

Node = Tuple[int, int]  # (p_cls, code concept id; 0 for the parent node)


def all_nodes() -> List[Node]:
    nodes: List[Node] = [(p, 0) for p in LCH_PARENTS]
    for p, children in LCH_CHILDREN.items():
        nodes.extend((p, g) for g, _, _ in children)
    return nodes


LOCAL_ID = {g: local for children in LCH_CHILDREN.values() for g, local, _ in children}


@torch.no_grad()
def predict_nodes(model: UniLapSeg, imgs: torch.Tensor, nodes: List[Node], device: torch.device):
    """Return {node: (probs (B,H,W) float16, confs (B,))} for the requested nodes."""
    out = {}
    B = imgs.shape[0]
    for p_cls, c_cls in nodes:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, conf = model(x=imgs, p_cls=p_cls, c_cls=c_cls)
        probs = torch.sigmoid(logits.float()).cpu().numpy()[:, 0].astype(np.float16)
        out[(p_cls, c_cls)] = (probs, conf.float().view(B).cpu().numpy())
    return out


def assemble_lch(
    preds: Dict[Node, Tuple[np.ndarray, np.ndarray]],
    keep: Dict[Node, np.ndarray],
    overlap_by: str,
) -> np.ndarray:
    """Assemble 4-channel LCH arrays from the retained masks of a batch."""
    any_pred = next(iter(preds.values()))[0]
    B, H, W = any_pred.shape
    lch = np.zeros((B, H, W, 4), dtype=np.uint8)
    best_parent = np.full((B, H, W), -1.0, dtype=np.float32)

    def score(node: Node, i: int) -> np.ndarray:
        probs, confs = preds[node]
        if overlap_by == "confidence":
            return np.full((H, W), float(confs[i]), dtype=np.float32)
        return probs[i].astype(np.float32)

    # Parent channel from parent predictions
    for p_cls in LCH_PARENTS:
        node = (p_cls, 0)
        if node not in preds:
            continue
        for i in np.nonzero(keep[node])[0]:
            fg = preds[node][0][i] > 0.5
            s = score(node, i)
            upd = fg & (s > best_parent[i])
            lch[i, upd, 0] = p_cls
            best_parent[i, upd] = s[upd]

    # Child channels; the parent channel is kept consistent with retained child masks
    for p_cls, children in LCH_CHILDREN.items():
        best_child = np.full((B, H, W), -1.0, dtype=np.float32)
        for g, local_id, _ in children:
            node = (p_cls, g)
            if node not in preds:
                continue
            for i in np.nonzero(keep[node])[0]:
                fg = preds[node][0][i] > 0.5
                s = score(node, i)
                upd = fg & (s > best_child[i])
                lch[i, upd, p_cls] = local_id
                lch[i, upd, 0] = p_cls
                best_child[i, upd] = s[upd]
    return lch


def build_loader(image_paths: List[str], batch: int, num_workers: int) -> DataLoader:
    ds = UnlabeledImageDataset(image_paths, img_size=1024)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=num_workers, pin_memory=True)


def score_pass(model, loader, nodes, min_fg, device) -> List[dict]:
    """Pass 1 (topk mode): record the confidence of every candidate mask."""
    records: List[dict] = []
    for batch in tqdm(loader, desc="Pass 1/2: scoring candidate masks"):
        imgs = batch["image"].to(device, non_blocking=True)
        ids = batch["image_id"]
        preds = predict_nodes(model, imgs, nodes, device)
        for node, (probs, confs) in preds.items():
            fg_pix = (probs > 0.5).reshape(probs.shape[0], -1).sum(axis=1)
            for i, fid in enumerate(ids):
                if int(fg_pix[i]) >= min_fg:
                    records.append({"frame_id": fid, "p_cls": node[0], "c_cls": node[1],
                                    "confidence": float(confs[i]), "fg_pixels": int(fg_pix[i])})
    return records


def select_topk(records: List[dict], ratio: float, scope: str) -> Set[Tuple[str, int, int]]:
    """Keep the top ``ratio`` of candidate masks ranked by confidence (globally or per node)."""
    groups: Dict[object, List[dict]] = {}
    for r in records:
        key = "all" if scope == "global" else (r["p_cls"], r["c_cls"])
        groups.setdefault(key, []).append(r)
    selected: Set[Tuple[str, int, int]] = set()
    for rs in groups.values():
        rs = sorted(rs, key=lambda r: r["confidence"], reverse=True)
        k = int(math.ceil(ratio * len(rs)))
        selected.update((r["frame_id"], r["p_cls"], r["c_cls"]) for r in rs[:k])
    return selected


def write_pass(model, loader, nodes, output_npy_dir, device, overlap_by, min_fg,
               selected: Optional[Set[Tuple[str, int, int]]] = None, conf_threshold: float = 0.85):
    """Pass 2 (or the single pass of threshold mode): write LCH arrays and frame lists."""
    os.makedirs(output_npy_dir, exist_ok=True)
    class_meta = {f"channel_{p}": {f"class_{local}": {"train_frame_ids": []} for _, local, _ in ch}
                  for p, ch in LCH_CHILDREN.items()}
    channel_meta = {f"channel_{p}": {"train_frame_ids": []} for p in LCH_PARENTS}
    kept: List[dict] = []
    desc = "Pass 2/2: writing pseudo-labels" if selected is not None else "Pseudo-labeling (threshold)"
    for batch in tqdm(loader, desc=desc):
        imgs = batch["image"].to(device, non_blocking=True)
        ids = list(batch["image_id"])
        if selected is not None:
            need = [n for n in nodes if any((fid, n[0], n[1]) in selected for fid in ids)]
            if not need:
                continue
        else:
            need = nodes
        preds = predict_nodes(model, imgs, need, device)
        keep: Dict[Node, np.ndarray] = {}
        for node, (probs, confs) in preds.items():
            fg_pix = (probs > 0.5).reshape(probs.shape[0], -1).sum(axis=1)
            if selected is not None:
                k = np.array([(fid, node[0], node[1]) in selected for fid in ids])
            else:
                k = confs >= conf_threshold
            keep[node] = k & (fg_pix >= min_fg)
            for i in np.nonzero(keep[node])[0]:
                p_cls, c_cls = node
                if c_cls == 0:
                    channel_meta[f"channel_{p_cls}"]["train_frame_ids"].append(ids[i])
                else:
                    class_meta[f"channel_{p_cls}"][f"class_{LOCAL_ID[c_cls]}"]["train_frame_ids"].append(ids[i])
                kept.append({"frame_id": ids[i], "node": concept_tag(p_cls, c_cls),
                             "confidence": round(float(confs[i]), 5), "fg_pixels": int(fg_pix[i])})
        lch = assemble_lch(preds, keep, overlap_by)
        for i, fid in enumerate(ids):
            if lch[i].any():
                np.save(os.path.join(output_npy_dir, f"{fid}.npy"), lch[i])

    for meta in channel_meta.values():
        meta["train_frame_ids"] = list(dict.fromkeys(meta["train_frame_ids"]))
    for cl in class_meta.values():
        for meta in cl.values():
            meta["train_frame_ids"] = list(dict.fromkeys(meta["train_frame_ids"]))
    return class_meta, channel_meta, kept


def load_exclusions(path: str) -> List[str]:
    """Frame-id prefixes (e.g., video identifiers) to exclude for video-level deduplication."""
    if not path:
        return []
    with open(path, "r") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Confidence-driven Evolving Labeling.")
    parser.add_argument("--unlabeled_dir", type=str, required=True, help="Directory of unlabeled PNG images")
    parser.add_argument("--checkpoint", type=str, required=True, help="Trained LapFM checkpoint (.pth)")
    parser.add_argument("--pretrain_weight", type=str, default="pretrains/sam2_hiera_large.pt")
    parser.add_argument("--output_npy_dir", type=str, default="dataset/npy")
    parser.add_argument("--output_splits_dir", type=str, default="splits")
    parser.add_argument("--select_mode", type=str, default="topk", choices=["topk", "threshold"])
    parser.add_argument("--top_ratio", type=float, default=0.7, help="Selection ratio t of the topk mode")
    parser.add_argument("--rank_scope", type=str, default="global", choices=["global", "node"],
                        help="Rank all candidate masks together (global) or within each LCH node (node)")
    parser.add_argument("--conf_threshold", type=float, default=0.85, help="Threshold of the threshold mode")
    parser.add_argument("--overlap_by", type=str, default="confidence", choices=["confidence", "probability"])
    parser.add_argument("--min_fg_pixels", type=int, default=64)
    parser.add_argument("--exclude_list", type=str, default="",
                        help="Text file of frame-id prefixes (videos) excluded from pseudo-labeling, e.g., "
                             "videos that appear in the validation/test sets of the human-annotated datasets")
    parser.add_argument("--report_threshold", type=float, default=0.9,
                        help="Threshold for reporting the proportions of high/low-confidence pseudo-labels")
    parser.add_argument("--export_training_split", action="store_true",
                        help="Also write *_pseudo_split.json files read by train_parent.py / train_child.py")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--iteration", type=int, default=1, help="Evolving labeling iteration index (1..3)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_paths = sorted(glob.glob(os.path.join(args.unlabeled_dir, "*.png")))
    excl = load_exclusions(args.exclude_list)
    if excl:
        n0 = len(image_paths)
        image_paths = [p for p in image_paths if not os.path.basename(p).startswith(tuple(excl))]
        print(f"Excluded {n0 - len(image_paths)} frames from {len(excl)} prefixes")
    assert image_paths, f"No PNG images found in {args.unlabeled_dir}"
    print(f"[Iter {args.iteration}] {len(image_paths)} images | mode={args.select_mode} "
          f"(t={args.top_ratio}, scope={args.rank_scope}) | overlap_by={args.overlap_by}")

    hydra.core.global_hydra.GlobalHydra.instance().clear()
    hydra.initialize_config_module("sam2_configs", version_base="1.2")
    model = UniLapSeg(build_sam2("sam2_hiera_l.yaml", args.pretrain_weight, mode="eval"))
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=True)
    model = model.to(device).eval()

    nodes = all_nodes()
    loader = build_loader(image_paths, args.batch, args.num_workers)
    os.makedirs(args.output_splits_dir, exist_ok=True)

    if args.select_mode == "topk":
        records = score_pass(model, loader, nodes, args.min_fg_pixels, device)
        selected = select_topk(records, args.top_ratio, args.rank_scope)
        n_high = sum(r["confidence"] >= args.report_threshold for r in records)
        print(f"Candidates: {len(records)} | retained (top {args.top_ratio:.0%}): {len(selected)} | "
              f"conf>={args.report_threshold}: {n_high / max(len(records), 1):.2%}")
        with open(os.path.join(args.output_splits_dir, f"pseudo_candidates_iter{args.iteration}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["frame_id", "p_cls", "c_cls", "confidence", "fg_pixels"])
            w.writeheader()
            w.writerows(records)
        class_meta, channel_meta, kept = write_pass(
            model, loader, nodes, args.output_npy_dir, device, args.overlap_by, args.min_fg_pixels, selected=selected)
    else:
        class_meta, channel_meta, kept = write_pass(
            model, loader, nodes, args.output_npy_dir, device, args.overlap_by, args.min_fg_pixels,
            conf_threshold=args.conf_threshold)

    outputs = {
        f"class_specific_meta_pseudo_iter{args.iteration}.json": class_meta,
        f"channel_specific_meta_pseudo_iter{args.iteration}.json": channel_meta,
    }
    if args.export_training_split:
        outputs["class_specific_meta_pseudo_split.json"] = class_meta
        outputs["channel_specific_meta_pseudo_split.json"] = channel_meta
    for name, meta in outputs.items():
        with open(os.path.join(args.output_splits_dir, name), "w") as f:
            json.dump(meta, f, indent=2)
    with open(os.path.join(args.output_splits_dir, f"pseudo_retained_iter{args.iteration}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_id", "node", "confidence", "fg_pixels"])
        w.writeheader()
        w.writerows(kept)
    print(f"Retained masks: {len(kept)} | saved metadata to {args.output_splits_dir}")


if __name__ == "__main__":
    main()
