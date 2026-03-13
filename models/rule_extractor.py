"""
Rule Extractor — Hierarchical GNN
==================================
Takes a superpoint graph and extracts a *rule embedding* R ∈ ℝ^256
that encodes the four types of scene grammar rules:

  Rule 1 — Vertical Support     (ground supports objects)
  Rule 2 — Semantic Containment (coarse regions contain fine subregions)
  Rule 3 — Boundary Co-occurrence (hard boundaries → geometric change)
  Rule 4 — Scene Co-occurrence  (class co-occurrence statistics)

Architecture
------------
  GNN Layer 1  →  local relation aggregation   (receptive field: 1-hop)
  GNN Layer 2  →  object-scale relation        (receptive field: 2-hop)
  GNN Layer 3  →  scene-scale global pool      (full graph summary)
  Rule Head    →  multi-label classification   (16-dim binary vector)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ── Graph Attention Convolution ──────────────────────────────────────────────

class GraphAttentionConv(nn.Module):
    """
    Single graph attention layer (GAT-style) operating on superpoint graphs.

    node_dim  : input node feature dimension
    edge_dim  : input edge feature dimension
    out_dim   : output node feature dimension
    """

    def __init__(self, node_dim: int, edge_dim: int, out_dim: int,
                 num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = out_dim // num_heads

        # Node projection
        self.node_proj = nn.Linear(node_dim, out_dim, bias=False)
        # Attention score: concat(h_i, h_j, e_ij) → scalar per head
        self.attn_fc   = nn.Linear(2 * out_dim + edge_dim, num_heads)
        # Edge feature projection (broadcast to node dim)
        self.edge_proj = nn.Linear(edge_dim, out_dim)
        # Output norm
        self.norm      = nn.LayerNorm(out_dim)
        self.act       = nn.GELU()

    def forward(
        self,
        x        : torch.Tensor,   # (S, node_dim)
        edge_index: torch.Tensor,  # (2, E)
        edge_attr : torch.Tensor,  # (E, edge_dim)
    ) -> torch.Tensor:
        """Returns updated node features (S, out_dim)."""
        S = x.shape[0]
        h = self.node_proj(x)                          # (S, out_dim)
        src, dst = edge_index[0], edge_index[1]        # (E,)

        # Attention weights
        h_src   = h[src]                               # (E, out_dim)
        h_dst   = h[dst]
        e_feat  = self.edge_proj(edge_attr)            # (E, out_dim)
        alpha   = self.attn_fc(
            torch.cat([h_src, h_dst, edge_attr], dim=-1)
        )                                              # (E, num_heads)
        alpha   = F.leaky_relu(alpha, 0.2)
        # Softmax per destination node
        alpha_exp = torch.exp(alpha)                   # (E, H)
        denom     = torch.zeros(S, self.num_heads, device=x.device)
        denom.scatter_add_(0, dst.unsqueeze(-1).expand_as(alpha_exp), alpha_exp)
        alpha_norm = alpha_exp / (denom[dst] + 1e-8)  # (E, H)

        # Message = alpha * (h_src + e_feat)
        msg = alpha_norm.unsqueeze(-1) * (
            (h_src + e_feat).view(-1, self.num_heads, self.head_dim)
        )                                              # (E, H, head_dim)
        msg = msg.view(-1, self.num_heads * self.head_dim)  # (E, out_dim)

        # Aggregate
        agg = torch.zeros(S, self.num_heads * self.head_dim, device=x.device)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(msg), msg)

        out = self.act(self.norm(agg + h))             # residual
        return out


# ── Rule Extractor ───────────────────────────────────────────────────────────

class RuleExtractor(nn.Module):
    """
    Hierarchical GNN that processes a superpoint graph and produces:
      (a) rule_embedding  : (B, rule_emb_dim)  — compact scene grammar vector
      (b) rule_logits     : (B, num_rules)      — multi-label rule predictions
      (c) node_features   : (S_total, hidden)   — enriched node embeddings

    Args:
        node_in_dim   : Dimensionality of input superpoint features (17 by default).
        edge_in_dim   : Dimensionality of input edge features (5 by default).
        hidden_dim    : Internal GNN hidden dimension.
        rule_emb_dim  : Output rule embedding dimension.
        num_rules     : Number of binary grammar rules to predict.
        num_heads     : Attention heads in each GAT layer.
    """

    NUM_PREDEFINED_RULES = 16  # 4 types × 4 sub-rules each

    def __init__(
        self,
        node_in_dim : int = 17,
        edge_in_dim : int = 5,
        hidden_dim  : int = 128,
        rule_emb_dim: int = 256,
        num_rules   : int = 16,
        num_heads   : int = 4,
    ):
        super().__init__()
        self.hidden_dim   = hidden_dim
        self.rule_emb_dim = rule_emb_dim

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Three GNN layers (increasing receptive field)
        self.gnn1 = GraphAttentionConv(hidden_dim, edge_in_dim, hidden_dim, num_heads)
        self.gnn2 = GraphAttentionConv(hidden_dim, edge_in_dim, hidden_dim, num_heads)
        self.gnn3 = GraphAttentionConv(hidden_dim, edge_in_dim, hidden_dim, num_heads)

        # Global graph pooling → rule embedding
        # We use a gated global attention pooling
        self.gate_proj  = nn.Linear(hidden_dim, 1)
        self.value_proj = nn.Linear(hidden_dim, rule_emb_dim)

        # Rule classification head (multi-label)
        self.rule_head = nn.Sequential(
            nn.Linear(rule_emb_dim, rule_emb_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(rule_emb_dim // 2, num_rules),
        )

    # ── Physical rule confidence (geometry-based, no learnable params) ─────

    @staticmethod
    def compute_support_confidence(
        node_feats : torch.Tensor,   # (S, 17)
        edge_index : torch.Tensor,   # (2, E)
    ) -> torch.Tensor:
        """
        Rule 1 — Vertical Support.
        Score each edge by how well it encodes a ground-support relationship:
          higher score if source node is low (ground) and target is above it.
        Returns edge_conf : (E,) in [0, 1].
        """
        src, dst      = edge_index[0], edge_index[1]
        h_src         = node_feats[src, 10]   # mean height of source superpoint
        h_dst         = node_feats[dst, 10]
        planarity_src = node_feats[src, 14]   # planarity (high → planar → ground)
        delta_h       = (h_dst - h_src).clamp(min=0.0)  # target should be higher
        conf          = torch.sigmoid(delta_h * planarity_src * 5.0)
        return conf

    @staticmethod
    def compute_boundary_confidence(
        node_feats : torch.Tensor,
        edge_index : torch.Tensor,
        edge_attr  : torch.Tensor,  # (E, 5): [dist, n_angle, dh, d_inten, d_curv]
    ) -> torch.Tensor:
        """
        Rule 3 — Boundary Co-occurrence.
        High score when adjacent superpoints have very different normals
        (hard geometric boundary).
        Returns edge_conf : (E,) in [0, 1].
        """
        n_angle_diff = edge_attr[:, 1]   # 1 - |n_i · n_j|, large = hard boundary
        return n_angle_diff.clamp(0.0, 1.0)

    # ── Forward ─────────────────────────────────────────────────────────────

    def forward(
        self,
        node_features : torch.Tensor,   # (S, node_in_dim)
        edge_index    : torch.Tensor,   # (2, E)
        edge_attr     : torch.Tensor,   # (E, edge_in_dim)
        batch         : Optional[torch.Tensor] = None,  # (S,) batch assignment
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        rule_embedding : (B, rule_emb_dim) — scene-level grammar vector
        rule_logits    : (B, num_rules)    — unnormalised rule probabilities
        node_out       : (S, hidden_dim)   — enriched per-node features
        """
        S = node_features.shape[0]
        if batch is None:
            batch = torch.zeros(S, dtype=torch.long, device=node_features.device)

        # Project input
        h = self.input_proj(node_features)    # (S, hidden)

        # GNN forward passes
        h = self.gnn1(h, edge_index, edge_attr)
        h = self.gnn2(h, edge_index, edge_attr)
        h = self.gnn3(h, edge_index, edge_attr)

        # Gated global attention pooling (per graph in batch)
        gates  = torch.sigmoid(self.gate_proj(h))   # (S, 1)
        values = self.value_proj(h)                  # (S, rule_emb_dim)
        weighted = gates * values                    # (S, rule_emb_dim)

        B = int(batch.max().item()) + 1
        rule_emb = torch.zeros(B, self.rule_emb_dim, device=h.device)
        gate_sum = torch.zeros(B, 1, device=h.device)
        rule_emb.scatter_add_(0, batch.unsqueeze(-1).expand_as(weighted), weighted)
        gate_sum.scatter_add_(0, batch.unsqueeze(-1), gates)
        rule_emb = rule_emb / (gate_sum + 1e-8)     # (B, rule_emb_dim)

        rule_logits = self.rule_head(rule_emb)       # (B, num_rules)

        return rule_emb, rule_logits, h
