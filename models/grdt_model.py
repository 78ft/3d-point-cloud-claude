"""
GRDT Full Model
===============
Combines:
  1. PTv3Backbone        — per-point feature extraction
  2. RuleExtractor       — superpoint-graph grammar rule extractor
  3. SegmentationHead    — per-point class logits
  4. RuleDistillationHead— KL-based rule embedding alignment (source → target)

Forward modes:
  'source'   : supervised training on labelled source domain
  'distill'  : rule-embedding distillation on unlabelled target domain
  'finetune' : pseudo-label fine-tuning of seg head on target domain
  'infer'    : inference only (returns per-point class logits)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .ptv3_backbone import PTv3Backbone
from .rule_extractor import RuleExtractor


# ── Losses ───────────────────────────────────────────────────────────────────

class RuleDistillationLoss(nn.Module):
    """
    KL-divergence loss between source and target rule embedding distributions.

    The target network's rule embeddings are softened with temperature T
    and aligned towards source embeddings, following the standard
    knowledge-distillation paradigm (Hinton et al., 2015).

    Additionally, a geometry-anchored weighting upweights edges where
    the physical prior is highly confident (support / boundary confidence).
    """

    def __init__(self, temperature: float = 2.0):
        super().__init__()
        self.T = temperature

    def forward(
        self,
        emb_source    : torch.Tensor,   # (B, D)
        emb_target    : torch.Tensor,   # (B, D)
        geo_confidence: Optional[torch.Tensor] = None,  # (B,) in [0,1]
    ) -> torch.Tensor:
        p_src = F.softmax(emb_source / self.T, dim=-1)
        p_tgt = F.softmax(emb_target / self.T, dim=-1)
        # KL(p_tgt || p_src)
        kl = F.kl_div(p_tgt.log(), p_src, reduction="none").sum(dim=-1)  # (B,)
        if geo_confidence is not None:
            kl = kl * geo_confidence
        return kl.mean() * (self.T ** 2)


class RuleConsistencyLoss(nn.Module):
    """
    Enforces consistency between predicted per-point labels and scene grammar rules.

    For each edge (i, j) in the superpoint graph:
      - Support rule: if pred(i) ∈ Ground and pred(j) ∈ Object, boost confidence.
      - Boundary rule: if pred(i) ≠ pred(j), penalise low boundary-geometry score.

    Returns a scalar regularisation loss.
    """

    GROUND_CLASSES  = {9, 10, 11, 12}   # road, parking, sidewalk, other-ground
    OBJECT_CLASSES  = {1, 2, 3, 4, 5, 6, 7, 8}  # all movable objects

    def __init__(self, lambda_support: float = 1.0, lambda_boundary: float = 0.5):
        super().__init__()
        self.lambda_support  = lambda_support
        self.lambda_boundary = lambda_boundary

    def forward(
        self,
        sp_logits  : torch.Tensor,   # (S, C) per-superpoint class logits
        edge_index : torch.Tensor,   # (2, E)
        edge_attr  : torch.Tensor,   # (E, 5)
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        probs    = F.softmax(sp_logits, dim=-1)            # (S, C)
        pred_cls = probs.argmax(dim=-1)                    # (S,)

        # ── Support rule loss ───────────────────────────────────────────────
        # If src is ground AND dst is an object, the prediction pair is
        # "grammar-consistent"; reward higher confidence.
        ground_mask = torch.zeros(sp_logits.shape[0], dtype=torch.bool,
                                  device=sp_logits.device)
        object_mask = ground_mask.clone()
        for c in self.GROUND_CLASSES:
            if c < sp_logits.shape[1]:
                ground_mask |= (pred_cls == c)
        for c in self.OBJECT_CLASSES:
            if c < sp_logits.shape[1]:
                object_mask |= (pred_cls == c)

        support_pair = ground_mask[src] & object_mask[dst]
        height_diff  = edge_attr[:, 2].clamp(min=0.0)     # Δheight

        # Penalise if support pair exists but height difference is small
        support_loss = (support_pair.float() *
                        torch.relu(0.5 - height_diff)).mean()

        # ── Boundary rule loss ──────────────────────────────────────────────
        # If two adjacent superpoints have different predicted classes,
        # the geometric boundary score (normal angle) should be high.
        diff_label   = (pred_cls[src] != pred_cls[dst]).float()  # (E,)
        n_angle      = edge_attr[:, 1]    # high = hard boundary
        # Loss: different labels but low geometric boundary signal → penalise
        boundary_loss = (diff_label * torch.relu(0.3 - n_angle)).mean()

        return (self.lambda_support  * support_loss
                + self.lambda_boundary * boundary_loss)


# ── Segmentation Head ─────────────────────────────────────────────────────────

class SegmentationHead(nn.Module):
    """Simple 2-layer MLP classification head."""

    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── GRDT Main Model ───────────────────────────────────────────────────────────

class GRDTModel(nn.Module):
    """
    Grammar Rule Distillation for Domain Transfer (GRDT).

    Parameters
    ----------
    num_classes_src : Number of semantic classes in the source domain.
    num_classes_tgt : Number of classes in the target domain (superclasses).
    backbone_cfg    : dict forwarded to PTv3Backbone.__init__
    extractor_cfg   : dict forwarded to RuleExtractor.__init__
    distill_temp    : Temperature for rule distillation KL loss.
    """

    def __init__(
        self,
        num_classes_src: int = 20,
        num_classes_tgt: int = 7,
        backbone_cfg   : Optional[Dict] = None,
        extractor_cfg  : Optional[Dict] = None,
        distill_temp   : float = 2.0,
    ):
        super().__init__()
        backbone_cfg  = backbone_cfg  or {}
        extractor_cfg = extractor_cfg or {}

        # Shared backbone
        self.backbone = PTv3Backbone(**backbone_cfg)
        feat_dim      = backbone_cfg.get("out_dim", 64)

        # Rule extractor operating on superpoint graph
        self.rule_extractor = RuleExtractor(**extractor_cfg)
        rule_emb_dim        = extractor_cfg.get("rule_emb_dim", 256)

        # Segmentation heads
        self.seg_head_src = SegmentationHead(feat_dim, num_classes_src)
        self.seg_head_tgt = SegmentationHead(feat_dim, num_classes_tgt)

        # Losses
        self.distill_loss    = RuleDistillationLoss(temperature=distill_temp)
        self.consistency_loss= RuleConsistencyLoss()
        self.ce_loss         = nn.CrossEntropyLoss(ignore_index=0)

    # ── Point-to-superpoint pooling ─────────────────────────────────────────

    @staticmethod
    def pool_to_superpoints(
        point_feats: torch.Tensor,   # (N, C)
        sp_ids     : torch.Tensor,   # (N,) int
    ) -> torch.Tensor:
        """Mean-pool point features to superpoint features."""
        S   = int(sp_ids.max().item()) + 1
        out = torch.zeros(S, point_feats.shape[1], device=point_feats.device)
        cnt = torch.zeros(S, device=point_feats.device)
        idx = sp_ids.unsqueeze(-1).expand_as(point_feats)
        out.scatter_add_(0, idx, point_feats)
        cnt.scatter_add_(0, sp_ids, torch.ones(len(sp_ids), device=sp_ids.device))
        return out / (cnt.unsqueeze(-1) + 1e-8)

    @staticmethod
    def unpool_to_points(
        sp_feats: torch.Tensor,   # (S, C)
        sp_ids  : torch.Tensor,   # (N,)
    ) -> torch.Tensor:
        """Broadcast superpoint features back to per-point features."""
        return sp_feats[sp_ids]

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        batch      : Dict[str, torch.Tensor],
        mode       : str = "source",
        src_rule_emb: Optional[torch.Tensor] = None,  # for distillation
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            batch       : output of DataLoader (keys: points, intensity, labels,
                          superpoint_ids, [node_features, edge_index, edge_attr])
            mode        : 'source' | 'distill' | 'finetune' | 'infer'
            src_rule_emb: Pre-computed source-domain rule embedding (distill mode).

        Returns:
            Dictionary with losses and predictions (keys depend on mode).
        """
        pts        = batch["points"]       # (N, 3)
        intensity  = batch["intensity"]    # (N, 1)
        sp_ids     = batch["superpoint_ids"]  # (N,)

        x_in = torch.cat([pts, intensity], dim=-1)   # (N, 4)

        # ── Backbone feature extraction ──────────────────────────────────
        point_feats, enc_feats = self.backbone(x_in, pts)   # (N, out_dim)

        # ── Superpoint graph inputs ──────────────────────────────────────
        has_graph = "node_features" in batch
        if has_graph:
            node_feats = batch["node_features"]   # (S, 17)
            edge_index = batch["edge_index"]      # (2, E)
            edge_attr  = batch["edge_attr"]       # (E, 5)
            # Enrich node features with pooled backbone features
            sp_backbone_feats = self.pool_to_superpoints(point_feats, sp_ids)
            # Concatenate geometric and learned features
            node_feats_aug = torch.cat([
                node_feats,
                sp_backbone_feats[:node_feats.shape[0]]
            ], dim=-1) if sp_backbone_feats.shape[0] == node_feats.shape[0] \
              else node_feats

            rule_emb, rule_logits, node_out = self.rule_extractor(
                node_feats_aug, edge_index, edge_attr
            )
        else:
            rule_emb = rule_logits = node_out = None

        out = {}

        # ════════════════════════════════════════════════════════════════
        # SOURCE MODE: supervised training
        # ════════════════════════════════════════════════════════════════
        if mode == "source":
            labels       = batch["labels"]          # (N,)
            src_logits   = self.seg_head_src(point_feats)   # (N, C_src)

            # Standard cross-entropy segmentation loss
            loss_seg     = self.ce_loss(src_logits, labels)

            # Rule classification loss (multi-label BCE)
            loss_rule = torch.tensor(0.0, device=pts.device)
            if rule_logits is not None and "rule_labels" in batch:
                rule_labels  = batch["rule_labels"].float()   # (B, 16)
                loss_rule    = F.binary_cross_entropy_with_logits(
                    rule_logits, rule_labels
                )

            # Rule consistency regularisation
            loss_consist = torch.tensor(0.0, device=pts.device)
            if has_graph:
                sp_logits    = self.pool_to_superpoints(src_logits, sp_ids)
                loss_consist = self.consistency_loss(sp_logits, edge_index, edge_attr)

            loss_total   = loss_seg + 0.5 * loss_rule + 0.1 * loss_consist

            out.update({
                "loss"         : loss_total,
                "loss_seg"     : loss_seg,
                "loss_rule"    : loss_rule,
                "loss_consist" : loss_consist,
                "logits"       : src_logits,
                "rule_emb"     : rule_emb,
            })

        # ════════════════════════════════════════════════════════════════
        # DISTILL MODE: rule embedding alignment (target domain, no labels)
        # ════════════════════════════════════════════════════════════════
        elif mode == "distill":
            assert src_rule_emb is not None, "src_rule_emb required for distill mode"
            assert rule_emb is not None,     "Graph data required for distill mode"

            # Geometry-based confidence (physical prior anchor)
            geo_conf = None
            if has_graph:
                support_conf  = RuleExtractor.compute_support_confidence(
                    node_feats, edge_index
                )
                boundary_conf = RuleExtractor.compute_boundary_confidence(
                    node_feats, edge_index, edge_attr
                )
                # Scene-level confidence = mean edge confidence
                edge_conf = (support_conf + boundary_conf) / 2.0
                B         = int(rule_emb.shape[0])
                geo_conf  = edge_conf.mean().unsqueeze(0).expand(B)

            loss_kl = self.distill_loss(src_rule_emb, rule_emb, geo_conf)
            out.update({
                "loss"    : loss_kl,
                "loss_kl" : loss_kl,
                "rule_emb": rule_emb,
            })

        # ════════════════════════════════════════════════════════════════
        # FINETUNE MODE: pseudo-label self-training on target domain
        # ════════════════════════════════════════════════════════════════
        elif mode == "finetune":
            pseudo_labels = batch["pseudo_labels"]    # (N,) pre-computed
            confidence    = batch["confidence"]       # (N,) in [0, 1]

            tgt_logits   = self.seg_head_tgt(point_feats)   # (N, C_tgt)

            # Weighted cross-entropy: high-conf samples contribute more
            ce_per_point = F.cross_entropy(tgt_logits, pseudo_labels,
                                           reduction="none",
                                           ignore_index=0)
            loss_seg     = (confidence * ce_per_point).mean()

            # Rule consistency on target domain
            loss_consist = torch.tensor(0.0, device=pts.device)
            if has_graph:
                sp_logits    = self.pool_to_superpoints(tgt_logits, sp_ids)
                loss_consist = self.consistency_loss(sp_logits, edge_index, edge_attr)

            loss_total   = loss_seg + 0.1 * loss_consist
            out.update({
                "loss"        : loss_total,
                "loss_seg"    : loss_seg,
                "loss_consist": loss_consist,
                "logits"      : tgt_logits,
                "rule_emb"    : rule_emb,
            })

        # ════════════════════════════════════════════════════════════════
        # INFER MODE: inference only
        # ════════════════════════════════════════════════════════════════
        elif mode == "infer":
            tgt_logits = self.seg_head_tgt(point_feats)
            out.update({
                "logits"  : tgt_logits,
                "rule_emb": rule_emb,
            })
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return out
