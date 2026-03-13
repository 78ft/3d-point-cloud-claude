"""
Pseudo-label Fine-tune Trainer
================================
Iterative self-training on the target domain:
  1. Generate initial pseudo-labels using the source-trained model.
  2. Apply rule-consistency refinement (boost/suppress based on grammar rules).
  3. Fine-tune the target segmentation head on confident pseudo-labels.
  4. Repeat for N iterations, re-generating pseudo-labels each time.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Optional, Tuple

from models.grdt_model import GRDTModel
from utils.metrics     import SegMetrics
from utils.logger      import Logger


# ── Pseudo-label generation & refinement ────────────────────────────────────

@torch.no_grad()
def generate_pseudo_labels(
    model      : GRDTModel,
    dataloader : DataLoader,
    device     : torch.device,
    conf_low   : float = 0.5,
    conf_high  : float = 0.8,
    n_refine_iter: int = 5,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Generate and refine pseudo-labels for the entire target dataset.

    Returns
    -------
    result : dict mapping scan token/path → (pseudo_labels, confidence) arrays.
    """
    model.eval()
    result = {}

    for batch in dataloader:
        batch_gpu = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        out      = model(batch_gpu, mode="infer")
        logits   = out["logits"]                           # (N, C)
        probs    = F.softmax(logits, dim=-1)
        conf, pseudo = probs.max(dim=-1)                   # (N,), (N,)

        # ── Rule-consistency refinement ──────────────────────────────────
        if "edge_index" in batch_gpu and "node_features" in batch_gpu:
            pseudo, conf = _rule_refine(
                pseudo.clone(), conf.clone(),
                batch_gpu["superpoint_ids"],
                batch_gpu["node_features"],
                batch_gpu["edge_index"],
                batch_gpu["edge_attr"],
                n_iter=n_refine_iter,
            )

        # Store on CPU
        key = batch.get("token", batch.get("scan_path", str(len(result))))
        if isinstance(key, list):
            key = key[0]
        result[key] = (
            pseudo.cpu().numpy().astype(np.int64),
            conf.cpu().numpy().astype(np.float32),
        )

    return result


def _rule_refine(
    pseudo  : torch.Tensor,    # (N,) long
    conf    : torch.Tensor,    # (N,) float
    sp_ids  : torch.Tensor,    # (N,) long
    node_feats: torch.Tensor,  # (S, 17)
    edge_index: torch.Tensor,  # (2, E)
    edge_attr : torch.Tensor,  # (E, 5)
    n_iter    : int = 5,
    decay     : float = 0.7,
    boost     : float = 1.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Iterative rule-consistency refinement.
    For each edge (i,j) in the superpoint graph:
      - If the predicted label pair violates a grammar rule → decay confidence.
      - If the pair strongly confirms a rule → propagate/boost confidence.
    """
    GROUND_IDS  = {0, 1}    # superclass: ground
    OBJECT_IDS  = {3, 4, 5} # superclass: two-wheel, vehicle, human
    DECAY_THRESH = 0.5
    BOOST_THRESH = 0.7

    # Pool pseudo to superpoints (majority vote)
    S         = int(sp_ids.max().item()) + 1
    src_e, dst_e = edge_index[0], edge_index[1]

    def sp_majority_label(pseudo_pt, sp_ids_pt):
        sp_labels = torch.zeros(S, dtype=torch.long, device=pseudo_pt.device)
        for pt_id in range(len(pseudo_pt)):
            sp_labels[sp_ids_pt[pt_id]] = pseudo_pt[pt_id]  # last-write (approx)
        return sp_labels

    for _ in range(n_iter):
        sp_labels = sp_majority_label(pseudo, sp_ids)

        for e in range(len(src_e)):
            si, di      = int(src_e[e]), int(dst_e[e])
            lbl_i, lbl_j = int(sp_labels[si]), int(sp_labels[sj := di])

            height_diff = float(edge_attr[e, 2])   # Δheight
            n_angle     = float(edge_attr[e, 1])   # normal angle diff

            # Rule 1: support rule violation
            # If i is "object" and j is "ground" but j is above i → violates support
            if lbl_i in OBJECT_IDS and lbl_j in GROUND_IDS and height_diff < -0.5:
                pt_mask = sp_ids == di
                conf[pt_mask] *= decay

            # Rule 1: support confirmation
            if lbl_i in GROUND_IDS and lbl_j in OBJECT_IDS and height_diff > 0.3:
                pt_mask_j = sp_ids == di
                # Propagate label from higher-confidence superpoint
                if conf[sp_ids == si].mean() > conf[pt_mask_j].mean() + 0.1:
                    pseudo[pt_mask_j] = sp_labels[si]

            # Rule 3: boundary violation
            # Different labels but very smooth geometry boundary
            if lbl_i != lbl_j and n_angle < 0.1:
                # Likely over-segmentation noise; decay the lower-conf sp
                ci = float(conf[sp_ids == si].mean())
                cj = float(conf[sp_ids == di].mean())
                if cj < ci:
                    conf[sp_ids == di] *= decay
                else:
                    conf[sp_ids == si] *= decay

        # Clamp confidence
        conf = conf.clamp(0.0, 1.0)

    return pseudo, conf


# ── Fine-tune Trainer ────────────────────────────────────────────────────────

class FinetuneTrainer:
    """
    Iterative pseudo-label fine-tuning of the target segmentation head.

    Args:
        model       : GRDTModel with distilled weights.
        tgt_loader  : Target-domain DataLoader (no labels).
        val_loader  : Validation DataLoader with ground-truth labels.
        cfg         : Config dict.
        device      : torch.device.
        out_dir     : Checkpoint directory.
    """

    def __init__(
        self,
        model       : GRDTModel,
        tgt_loader  : DataLoader,
        val_loader  : DataLoader,
        cfg         : Dict,
        device      : torch.device,
        out_dir     : str = "experiments/finetune",
    ):
        self.model      = model.to(device)
        self.tgt_loader = tgt_loader
        self.val_loader = val_loader
        self.cfg        = cfg
        self.device     = device
        self.out_dir    = out_dir
        os.makedirs(out_dir, exist_ok=True)

        # Only fine-tune the target seg head; backbone uses tiny LR
        tgt_head_params = list(model.seg_head_tgt.parameters())
        backbone_params = list(model.backbone.parameters())
        self.optimizer  = AdamW([
            {"params": tgt_head_params, "lr": cfg.get("lr_head",     1e-4)},
            {"params": backbone_params, "lr": cfg.get("lr_backbone",  1e-5)},
        ], weight_decay=cfg.get("weight_decay", 1e-4))

        epochs          = cfg.get("finetune_epochs", 30)
        self.scheduler  = CosineAnnealingLR(self.optimizer, T_max=epochs,
                                             eta_min=1e-7)
        self.num_classes = cfg.get("num_classes_tgt", 7)
        self.metrics     = SegMetrics(self.num_classes)
        self.logger      = Logger(os.path.join(out_dir, "finetune.log"))
        self.best_miou   = 0.0

        self.n_iterations = cfg.get("pseudo_iterations", 5)
        self.epochs_per_iter = cfg.get("epochs_per_iter", 6)

    # ── Inner epoch ────────────────────────────────────────────────────────

    def _train_one_epoch(
        self,
        pseudo_cache: Dict,
    ) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        for batch in self.tgt_loader:
            token = batch.get("token", batch.get("scan_path"))
            if isinstance(token, list):
                token = token[0]
            if token not in pseudo_cache:
                continue

            pseudo_np, conf_np = pseudo_cache[token]
            pseudo   = torch.from_numpy(pseudo_np).long().to(self.device)
            conf_t   = torch.from_numpy(conf_np).float().to(self.device)

            # Trim/pad to match current batch size
            N = batch["points"].shape[0]
            pseudo = pseudo[:N]; conf_t = conf_t[:N]

            batch_gpu = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            batch_gpu["pseudo_labels"] = pseudo
            batch_gpu["confidence"]    = conf_t

            self.optimizer.zero_grad()
            out  = self.model(batch_gpu, mode="finetune")
            loss = out["loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        self.scheduler.step()
        return {"loss": total_loss / max(n_batches, 1)}

    # ── Validation ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        self.metrics.reset()

        for batch in self.val_loader:
            batch_gpu = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            out   = self.model(batch_gpu, mode="infer")
            preds = out["logits"].argmax(dim=-1).cpu()
            labs  = batch["labels"].cpu()
            self.metrics.update(preds.numpy(), labs.numpy())

        return self.metrics.compute()

    def save_checkpoint(self, iteration: int, epoch: int,
                        metrics: Dict, tag: str = "best"):
        ckpt = {
            "iteration"   : iteration,
            "epoch"       : epoch,
            "model_state" : self.model.state_dict(),
            "metrics"     : metrics,
        }
        path = os.path.join(self.out_dir, f"checkpoint_{tag}.pth")
        torch.save(ckpt, path)
        self.logger.info(f"Saved finetune checkpoint → {path}")

    # ── Main loop ──────────────────────────────────────────────────────────

    def run(self):
        self.logger.info(
            f"Iterative fine-tuning: {self.n_iterations} iterations × "
            f"{self.epochs_per_iter} epochs"
        )

        for it in range(1, self.n_iterations + 1):
            self.logger.info(
                f"\n── Iteration {it}/{self.n_iterations}: "
                "Generating pseudo-labels …"
            )
            pseudo_cache = generate_pseudo_labels(
                self.model, self.tgt_loader, self.device,
                conf_low  = self.cfg.get("conf_low",   0.5),
                conf_high = self.cfg.get("conf_high",  0.8),
                n_refine_iter=self.cfg.get("n_refine_iter", 5),
            )
            n_pseudo = len(pseudo_cache)
            self.logger.info(f"  Generated pseudo-labels for {n_pseudo} scans.")

            for ep in range(1, self.epochs_per_iter + 1):
                t0       = time.time()
                train_log= self._train_one_epoch(pseudo_cache)
                val_log  = self.validate()
                elapsed  = time.time() - t0
                miou     = val_log.get("mIoU", 0.0)

                self.logger.info(
                    f"  Iter {it} Epoch {ep:02d}/{self.epochs_per_iter} | "
                    f"loss={train_log['loss']:.4f} | "
                    f"val mIoU={miou:.4f} | time={elapsed:.1f}s"
                )

                if miou > self.best_miou:
                    self.best_miou = miou
                    self.save_checkpoint(it, ep, val_log, tag="best")

        self.logger.info(
            f"Fine-tuning complete. Best val mIoU = {self.best_miou:.4f}"
        )
