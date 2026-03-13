"""
Source-domain Supervised Trainer
=================================
Trains the PTv3 backbone + rule extractor on labelled SemanticKITTI data.

After training, the model produces:
  - a strong per-point feature extractor (backbone)
  - a calibrated rule embedding for the source domain
  - rule classification weights (which grammar rules are present)
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Optional

from models.grdt_model import GRDTModel
from utils.metrics     import SegMetrics
from utils.logger      import Logger


class SourceTrainer:
    """
    Supervised training on the source domain (SemanticKITTI).

    Args:
        model      : GRDTModel instance.
        train_loader, val_loader : DataLoader objects.
        cfg        : Training configuration dict.
        device     : torch.device.
        out_dir    : Directory to save checkpoints and logs.
    """

    def __init__(
        self,
        model       : GRDTModel,
        train_loader: DataLoader,
        val_loader  : DataLoader,
        cfg         : Dict,
        device      : torch.device,
        out_dir     : str = "experiments/source",
    ):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.cfg          = cfg
        self.device       = device
        self.out_dir      = out_dir
        os.makedirs(out_dir, exist_ok=True)

        # Optimiser: lower LR for backbone, higher for heads
        backbone_params   = list(model.backbone.parameters())
        head_params       = (list(model.seg_head_src.parameters())
                             + list(model.rule_extractor.parameters()))
        self.optimizer    = AdamW([
            {"params": backbone_params, "lr": cfg.get("lr_backbone", 5e-5)},
            {"params": head_params,     "lr": cfg.get("lr_head",     1e-4)},
        ], weight_decay=cfg.get("weight_decay", 1e-4))

        epochs = cfg.get("epochs", 50)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs,
                                           eta_min=1e-6)

        self.num_classes = cfg.get("num_classes_src", 20)
        self.metrics     = SegMetrics(self.num_classes)
        self.logger      = Logger(os.path.join(out_dir, "train.log"))
        self.best_miou   = 0.0

    # ── Training loop ──────────────────────────────────────────────────────

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = seg_loss = rule_loss = 0.0
        n_batches  = 0

        for batch in self.train_loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            self.optimizer.zero_grad()
            out  = self.model(batch, mode="source")
            loss = out["loss"]
            loss.backward()

            # Gradient clipping for stability
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()

            total_loss += loss.item()
            seg_loss   += out["loss_seg"].item()
            rule_loss  += out.get("loss_rule", torch.tensor(0.0)).item()
            n_batches  += 1

        self.scheduler.step()
        return {
            "loss_total": total_loss / n_batches,
            "loss_seg"  : seg_loss   / n_batches,
            "loss_rule" : rule_loss  / n_batches,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        self.metrics.reset()

        for batch in self.val_loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            out   = self.model(batch, mode="source")
            preds = out["logits"].argmax(dim=-1).cpu()
            labs  = batch["labels"].cpu()
            self.metrics.update(preds.numpy(), labs.numpy())

        return self.metrics.compute()

    def save_checkpoint(self, epoch: int, metrics: Dict, tag: str = "best"):
        ckpt = {
            "epoch"          : epoch,
            "model_state"    : self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "metrics"        : metrics,
        }
        path = os.path.join(self.out_dir, f"checkpoint_{tag}.pth")
        torch.save(ckpt, path)
        self.logger.info(f"Saved checkpoint → {path}")

    def run(self):
        epochs = self.cfg.get("epochs", 50)
        self.logger.info(f"Starting source training for {epochs} epochs …")

        for epoch in range(1, epochs + 1):
            t0        = time.time()
            train_log = self.train_epoch(epoch)
            val_log   = self.validate()
            elapsed   = time.time() - t0

            miou = val_log.get("mIoU", 0.0)
            self.logger.info(
                f"Epoch {epoch:03d}/{epochs} | "
                f"loss={train_log['loss_total']:.4f} | "
                f"seg={train_log['loss_seg']:.4f} | "
                f"rule={train_log['loss_rule']:.4f} | "
                f"val mIoU={miou:.4f} | "
                f"time={elapsed:.1f}s"
            )

            # Save best
            if miou > self.best_miou:
                self.best_miou = miou
                self.save_checkpoint(epoch, val_log, tag="best")

            # Periodic checkpoint
            if epoch % self.cfg.get("save_every", 10) == 0:
                self.save_checkpoint(epoch, val_log, tag=f"epoch{epoch:03d}")

        self.logger.info(f"Training complete. Best val mIoU = {self.best_miou:.4f}")
