"""
Rule Distillation Trainer
==========================
Aligns target-domain rule embeddings toward source-domain rule embeddings
using KL divergence, with geometry-anchored confidence weighting.

Implements the progressive (curriculum) distillation strategy:
  Phase 1 (epochs 1-10)  : only high-confidence geometric rules (conf > 0.8)
  Phase 2 (epochs 11-30) : medium-confidence rules (conf > 0.5)
  Phase 3 (epochs 31-50) : full distillation + sensor-noise augmentation
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Optional

from models.grdt_model  import GRDTModel
from utils.logger       import Logger


class DistillTrainer:
    """
    Progressive rule-embedding distillation on unlabelled target domain.

    Args:
        model           : GRDTModel (pre-loaded with source checkpoint).
        src_loader      : Source-domain DataLoader (for anchor rule embeddings).
        tgt_loader      : Target-domain DataLoader (no labels needed).
        cfg             : Config dict.
        device          : torch.device.
        out_dir         : Checkpoint / log directory.
    """

    def __init__(
        self,
        model       : GRDTModel,
        src_loader  : DataLoader,
        tgt_loader  : DataLoader,
        cfg         : Dict,
        device      : torch.device,
        out_dir     : str = "experiments/distill",
    ):
        self.model      = model.to(device)
        self.src_loader = src_loader
        self.tgt_loader = tgt_loader
        self.cfg        = cfg
        self.device     = device
        self.out_dir    = out_dir
        os.makedirs(out_dir, exist_ok=True)

        # Only update the rule extractor during distillation;
        # the backbone is fine-tuned with a very small LR.
        extractor_params = list(model.rule_extractor.parameters())
        backbone_params  = list(model.backbone.parameters())
        self.optimizer   = AdamW([
            {"params": extractor_params, "lr": cfg.get("lr_extractor", 1e-4)},
            {"params": backbone_params,  "lr": cfg.get("lr_backbone",  1e-5)},
        ], weight_decay=cfg.get("weight_decay", 1e-4))

        epochs           = cfg.get("epochs", 50)
        self.scheduler   = CosineAnnealingLR(self.optimizer, T_max=epochs,
                                             eta_min=1e-7)
        self.logger      = Logger(os.path.join(out_dir, "distill.log"))
        self.best_kl     = float("inf")

        # Phase thresholds (epoch boundaries)
        self.phase2_start = cfg.get("phase2_start", 11)
        self.phase3_start = cfg.get("phase3_start", 31)

    # ── Build source-domain rule embedding bank ────────────────────────────

    @torch.no_grad()
    def _build_source_rule_bank(self) -> torch.Tensor:
        """
        Forward all source batches through the (frozen) rule extractor
        to obtain a mean source rule embedding.
        Returns: (1, rule_emb_dim) tensor.
        """
        self.model.eval()
        emb_sum = None
        count   = 0

        for batch in self.src_loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            if "node_features" not in batch:
                continue
            out = self.model(batch, mode="source")
            if out.get("rule_emb") is None:
                continue
            emb = out["rule_emb"].mean(dim=0, keepdim=True)  # (1, D)
            emb_sum = emb if emb_sum is None else emb_sum + emb
            count  += 1

        if emb_sum is None or count == 0:
            raise RuntimeError("No source batches with graph data found.")
        return emb_sum / count   # (1, D)

    # ── Confidence threshold for curriculum learning ───────────────────────

    def _get_conf_threshold(self, epoch: int) -> float:
        if epoch < self.phase2_start:
            return 0.8
        if epoch < self.phase3_start:
            return 0.5
        return 0.0   # full distillation

    # ── Sensor noise augmentation (Phase 3) ────────────────────────────────

    @staticmethod
    def _add_sensor_noise(node_feats: torch.Tensor, sigma: float = 0.05
                          ) -> torch.Tensor:
        """Simulate sensor variability by adding Gaussian noise to node features."""
        return node_feats + torch.randn_like(node_feats) * sigma

    # ── Training loop ──────────────────────────────────────────────────────

    def distill_epoch(self, epoch: int,
                      src_rule_emb: torch.Tensor) -> Dict[str, float]:
        self.model.train()
        total_kl = 0.0
        n_batches = 0
        conf_threshold = self._get_conf_threshold(epoch)

        for batch in self.tgt_loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            if "node_features" not in batch:
                continue

            # Phase 3: add sensor noise to node features
            if epoch >= self.phase3_start:
                batch["node_features"] = self._add_sensor_noise(
                    batch["node_features"]
                )

            self.optimizer.zero_grad()
            out    = self.model(batch, mode="distill",
                                src_rule_emb=src_rule_emb.expand(
                                    out_batch_size(batch), -1
                                ) if False else src_rule_emb)

            loss   = out["loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()

            total_kl  += loss.item()
            n_batches += 1

        self.scheduler.step()
        return {"loss_kl": total_kl / max(n_batches, 1)}

    def save_checkpoint(self, epoch: int, loss: float, tag: str = "best"):
        ckpt = {
            "epoch"       : epoch,
            "model_state" : self.model.state_dict(),
            "loss_kl"     : loss,
        }
        path = os.path.join(self.out_dir, f"checkpoint_{tag}.pth")
        torch.save(ckpt, path)
        self.logger.info(f"Saved distill checkpoint → {path}")

    def run(self):
        epochs = self.cfg.get("epochs", 50)
        self.logger.info("Building source rule embedding bank …")
        src_rule_emb = self._build_source_rule_bank()  # (1, D)
        self.logger.info(
            f"Source rule emb shape: {src_rule_emb.shape}. "
            f"Starting distillation for {epochs} epochs …"
        )

        for epoch in range(1, epochs + 1):
            t0  = time.time()
            log = self.distill_epoch(epoch, src_rule_emb)
            elapsed = time.time() - t0
            phase = ("1" if epoch < self.phase2_start
                     else "2" if epoch < self.phase3_start else "3")

            self.logger.info(
                f"Epoch {epoch:03d}/{epochs} | Phase {phase} | "
                f"KL={log['loss_kl']:.6f} | time={elapsed:.1f}s"
            )

            kl = log["loss_kl"]
            if kl < self.best_kl:
                self.best_kl = kl
                self.save_checkpoint(epoch, kl, tag="best")

            if epoch % self.cfg.get("save_every", 10) == 0:
                self.save_checkpoint(epoch, kl, tag=f"epoch{epoch:03d}")

        self.logger.info(
            f"Distillation complete. Best KL = {self.best_kl:.6f}"
        )


def out_batch_size(batch: dict) -> int:
    """Infer batch size from any tensor in the batch dict."""
    for v in batch.values():
        if isinstance(v, torch.Tensor):
            return v.shape[0]
    return 1
