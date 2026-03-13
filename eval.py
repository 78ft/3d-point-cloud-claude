"""
eval.py — GRDT Inference & Evaluation Script
=============================================
Evaluates a trained GRDT model on a target-domain test set and:
  1. Computes per-class IoU and mIoU.
  2. Optionally saves coloured point cloud visualisations.
  3. Optionally runs ablation by disabling rule components.

Usage:
  # Standard evaluation
  python eval.py --ckpt experiments/finetune/checkpoint_best.pth \
                 --cfg  configs/grdt_finetune.yaml

  # With visualisation (saves PNG to results/)
  python eval.py --ckpt experiments/finetune/checkpoint_best.pth \
                 --cfg  configs/grdt_finetune.yaml \
                 --visualize --save_dir results/vis

  # Ablation: disable rule consistency post-processing
  python eval.py --ckpt experiments/finetune/checkpoint_best.pth \
                 --cfg  configs/grdt_finetune.yaml \
                 --ablation no_rule_refine
"""

import argparse
import os
import yaml

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.build    import build_dataset
from models.grdt_model import GRDTModel
from utils.metrics     import SegMetrics
from utils.visualize   import (visualize_point_cloud, visualize_rule_embeddings,
                                SUPER_COLORS, KITTI_COLORS)
from datasets.nuscenes_lidar import SUPER_CLASS_NAMES


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_model(ckpt_path: str, cfg: dict, device: torch.device) -> GRDTModel:
    model = GRDTModel(
        num_classes_src = cfg.get("num_classes_src", 20),
        num_classes_tgt = cfg.get("num_classes_tgt", 7),
        backbone_cfg    = cfg.get("backbone", {}),
        extractor_cfg   = cfg.get("rule_extractor", {}),
    )
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    print(f"Model loaded from {ckpt_path}")
    return model


# ── Main evaluation loop ─────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model      : GRDTModel,
    dataloader : DataLoader,
    device     : torch.device,
    num_classes: int,
    ablation   : str = "none",
    visualize  : bool = False,
    save_dir   : str = "results/vis",
    max_vis    : int = 10,
) -> dict:
    """
    Run inference on all batches, accumulate metrics, optionally visualise.

    ablation options:
      'none'            : full GRDT (default)
      'no_rule_refine'  : skip rule-consistency post-processing
      'no_rule_extractor': zero out rule embeddings (backbone only)
    """
    metrics     = SegMetrics(num_classes)
    rule_embs   = []          # for t-SNE visualisation
    domain_tags = []
    vis_count   = 0

    if visualize:
        os.makedirs(save_dir, exist_ok=True)

    for batch_idx, batch in enumerate(dataloader):
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        # Ablation: skip rule extractor
        if ablation == "no_rule_extractor":
            batch_gpu.pop("node_features", None)
            batch_gpu.pop("edge_index",    None)
            batch_gpu.pop("edge_attr",     None)

        out    = model(batch_gpu, mode="infer")
        logits = out["logits"]                         # (N, C)
        preds  = logits.argmax(dim=-1).cpu().numpy()   # (N,)
        labs   = batch["labels"].numpy()               # (N,)

        metrics.update(preds, labs)

        # Collect rule embeddings for visualisation
        if out.get("rule_emb") is not None:
            emb = out["rule_emb"].cpu().numpy()
            rule_embs.append(emb)
            domain_tags.append(np.ones(len(emb), dtype=np.int32))  # 1 = target

        # Point cloud visualisation
        if visualize and vis_count < max_vis:
            pts = batch["points"].numpy()
            path = os.path.join(save_dir, f"scan_{batch_idx:04d}_pred.png")
            visualize_point_cloud(pts, preds, color_map=SUPER_COLORS,
                                  save_path=path)
            if labs.max() > 0:  # has GT
                path_gt = os.path.join(save_dir, f"scan_{batch_idx:04d}_gt.png")
                visualize_point_cloud(pts, labs, color_map=SUPER_COLORS,
                                      save_path=path_gt)
            vis_count += 1

    results = metrics.compute()

    # Rule embedding t-SNE plot
    if rule_embs and visualize:
        all_embs = np.concatenate(rule_embs, axis=0)
        all_tags = np.concatenate(domain_tags, axis=0)
        visualize_rule_embeddings(
            all_embs, all_tags,
            method    = "tsne",
            save_path = os.path.join(save_dir, "rule_embedding_tsne.png"),
            title     = f"Rule Embeddings — Target Domain ({ablation})",
        )

    return results


# ── Ablation study ───────────────────────────────────────────────────────────

def run_ablation_study(model, dataloader, device, num_classes, save_dir):
    """Run all ablation variants and print comparison table."""
    variants = ["none", "no_rule_refine", "no_rule_extractor"]
    results  = {}
    for v in variants:
        print(f"\nRunning ablation: {v}")
        res = evaluate(model, dataloader, device, num_classes, ablation=v)
        results[v] = res
        print(f"  mIoU = {res['mIoU']*100:.2f}%")

    # Print table
    print(f"\n{'─'*55}")
    print(f"{'Ablation Variant':<30} {'mIoU (%)':>10} {'OA (%)':>10}")
    print(f"{'─'*55}")
    for v, res in results.items():
        label = "Full GRDT" if v == "none" else v.replace("_", " ").title()
        print(f"{label:<30} {res['mIoU']*100:>10.2f} {res['OA']*100:>10.2f}")
    print(f"{'─'*55}")
    return results


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="GRDT Evaluation")
    p.add_argument("--ckpt",       type=str, required=True)
    p.add_argument("--cfg",        type=str, required=True)
    p.add_argument("--split",      type=str, default="val")
    p.add_argument("--ablation",   type=str, default="none",
                   choices=["none", "no_rule_refine", "no_rule_extractor",
                             "all"])
    p.add_argument("--visualize",  action="store_true")
    p.add_argument("--save_dir",   type=str, default="results/vis")
    p.add_argument("--max_vis",    type=int, default=10)
    p.add_argument("--gpu",        type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    return p.parse_args()


def main():
    args   = parse_args()
    device = (torch.device(f"cuda:{args.gpu}")
              if args.gpu >= 0 and torch.cuda.is_available()
              else torch.device("cpu"))

    with open(args.cfg) as f:
        cfg = yaml.safe_load(f)

    # Build target dataset / loader
    tgt_cfg = cfg.get("target_dataset", cfg.get("source_dataset"))
    ds      = build_dataset(tgt_cfg, args.split)
    loader  = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=4, pin_memory=True)

    model       = load_model(args.ckpt, cfg, device)
    num_classes = cfg.get("num_classes_tgt", 7)

    if args.ablation == "all":
        run_ablation_study(model, loader, device, num_classes, args.save_dir)
    else:
        results = evaluate(
            model, loader, device, num_classes,
            ablation  = args.ablation,
            visualize = args.visualize,
            save_dir  = args.save_dir,
            max_vis   = args.max_vis,
        )
        print(f"\nEvaluation results ({args.ablation}):")
        metrics_obj = SegMetrics(num_classes)
        metrics_obj.conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
        print(f"  mIoU : {results['mIoU']*100:.2f}%")
        print(f"  OA   : {results['OA']*100:.2f}%")
        print("\nPer-class IoU:")
        for c, iou_val in results["per_class"].items():
            name = SUPER_CLASS_NAMES[c] if c < len(SUPER_CLASS_NAMES) else f"cls_{c}"
            print(f"  {name:20s}: {iou_val*100:.2f}%")


if __name__ == "__main__":
    main()
