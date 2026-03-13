"""
train.py — GRDT Main Training Entry Point
==========================================
Supports three training stages via the --stage argument:

  Stage 1 (source)  : Supervised training on SemanticKITTI
  Stage 2 (distill) : Rule-embedding distillation on nuScenes (no labels)
  Stage 3 (finetune): Pseudo-label iterative fine-tuning on nuScenes

Usage examples:
  # Stage 1: source training
  python train.py --stage source --cfg configs/grdt_source.yaml

  # Stage 2: rule distillation
  python train.py --stage distill --cfg configs/grdt_distill.yaml \
                  --source_ckpt experiments/source/checkpoint_best.pth

  # Stage 3: pseudo-label fine-tuning
  python train.py --stage finetune --cfg configs/grdt_finetune.yaml \
                  --source_ckpt experiments/distill/checkpoint_best.pth
"""

import argparse
import os
import random
import yaml

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.build    import build_dataset
from models.grdt_model import GRDTModel
from trainers          import SourceTrainer, DistillTrainer, FinetuneTrainer


# ── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Config loading ───────────────────────────────────────────────────────────

def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── DataLoader factory ───────────────────────────────────────────────────────

def make_loader(dataset_cfg: dict, split: str,
                batch_size: int, num_workers: int = 4,
                shuffle: bool = True) -> DataLoader:
    ds = build_dataset(dataset_cfg, split)
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = split == "train",
    )


# ── Model factory ────────────────────────────────────────────────────────────

def build_model(cfg: dict) -> GRDTModel:
    return GRDTModel(
        num_classes_src = cfg.get("num_classes_src", 20),
        num_classes_tgt = cfg.get("num_classes_tgt", 7),
        backbone_cfg    = cfg.get("backbone", {}),
        extractor_cfg   = cfg.get("rule_extractor", {}),
        distill_temp    = cfg.get("distill_temp", 2.0),
    )


def load_checkpoint(model: GRDTModel, path: str):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model_state", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {path}")
    if missing:
        print(f"  Missing keys ({len(missing)}): {missing[:5]} …")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]} …")


# ── Stage runners ────────────────────────────────────────────────────────────

def run_source(cfg: dict, device: torch.device):
    print("=" * 60)
    print("STAGE 1: Source-Domain Supervised Training")
    print("=" * 60)

    train_loader = make_loader(cfg["source_dataset"], "train",
                               cfg["batch_size"], cfg.get("num_workers", 4))
    val_loader   = make_loader(cfg["source_dataset"], "val",
                               cfg["batch_size"], shuffle=False)
    model        = build_model(cfg)

    trainer = SourceTrainer(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        cfg          = cfg,
        device       = device,
        out_dir      = cfg.get("out_dir", "experiments/source"),
    )
    trainer.run()


def run_distill(cfg: dict, device: torch.device, source_ckpt: str):
    print("=" * 60)
    print("STAGE 2: Rule-Embedding Distillation")
    print("=" * 60)

    src_loader = make_loader(cfg["source_dataset"], "train",
                             cfg["batch_size"], cfg.get("num_workers", 4))
    tgt_loader = make_loader(cfg["target_dataset"], "train",
                             cfg["batch_size"], cfg.get("num_workers", 4))
    model      = build_model(cfg)
    if source_ckpt:
        load_checkpoint(model, source_ckpt)

    trainer = DistillTrainer(
        model      = model,
        src_loader = src_loader,
        tgt_loader = tgt_loader,
        cfg        = cfg,
        device     = device,
        out_dir    = cfg.get("out_dir", "experiments/distill"),
    )
    trainer.run()


def run_finetune(cfg: dict, device: torch.device, source_ckpt: str):
    print("=" * 60)
    print("STAGE 3: Pseudo-Label Iterative Fine-Tuning")
    print("=" * 60)

    tgt_loader = make_loader(cfg["target_dataset"], "train",
                             cfg["batch_size"], cfg.get("num_workers", 4))
    val_loader = make_loader(cfg["target_dataset"], "val",
                             cfg["batch_size"], shuffle=False)
    model      = build_model(cfg)
    if source_ckpt:
        load_checkpoint(model, source_ckpt)

    trainer = FinetuneTrainer(
        model       = model,
        tgt_loader  = tgt_loader,
        val_loader  = val_loader,
        cfg         = cfg,
        device      = device,
        out_dir     = cfg.get("out_dir", "experiments/finetune"),
    )
    trainer.run()


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="GRDT Training")
    p.add_argument("--stage",       choices=["source", "distill", "finetune"],
                   required=True)
    p.add_argument("--cfg",         type=str, required=True,
                   help="Path to YAML config file")
    p.add_argument("--source_ckpt", type=str, default=None,
                   help="Path to source/distill checkpoint (for stages 2 & 3)")
    p.add_argument("--gpu",         type=int, default=0,
                   help="GPU device index (-1 = CPU)")
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main():
    args   = parse_args()
    set_seed(args.seed)
    cfg    = load_cfg(args.cfg)

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        print(f"Using GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    if args.stage == "source":
        run_source(cfg, device)
    elif args.stage == "distill":
        run_distill(cfg, device, args.source_ckpt)
    elif args.stage == "finetune":
        run_finetune(cfg, device, args.source_ckpt)


if __name__ == "__main__":
    main()
