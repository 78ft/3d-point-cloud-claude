"""
Semantic Segmentation Metrics
==============================
Computes per-class IoU, mean IoU (mIoU), and overall accuracy (OA).
Ignores class 0 (unlabelled / background) in mean calculations.
"""

import numpy as np
from typing import Dict


class SegMetrics:
    """
    Accumulates confusion matrix over batches and computes final metrics.

    Args:
        num_classes : Total number of classes (including ignore class 0).
        ignore_index: Class index to exclude from mIoU computation.
    """

    def __init__(self, num_classes: int, ignore_index: int = 0):
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.conf_mat = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(self, preds: np.ndarray, labels: np.ndarray):
        """
        Args:
            preds  : (N,) int64 predicted class indices.
            labels : (N,) int64 ground-truth class indices.
        """
        valid = labels != self.ignore_index
        preds  = preds[valid].astype(np.int64)
        labels = labels[valid].astype(np.int64)

        # Clip to valid range
        preds  = preds.clip(0, self.num_classes - 1)
        labels = labels.clip(0, self.num_classes - 1)

        np.add.at(self.conf_mat, (labels, preds), 1)

    def compute(self) -> Dict[str, float]:
        """
        Returns
        -------
        dict with keys:
            mIoU      : Mean IoU over non-ignored classes.
            OA        : Overall accuracy.
            per_class : per-class IoU dict (class_id → iou).
        """
        cm = self.conf_mat.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        iou = tp / (tp + fp + fn + 1e-8)

        # Exclude ignore class
        valid_classes = [
            c for c in range(self.num_classes) if c != self.ignore_index
        ]
        miou = iou[valid_classes].mean()

        total  = cm.sum()
        oa     = tp.sum() / (total + 1e-8)

        per_class = {c: float(iou[c]) for c in valid_classes}

        return {
            "mIoU"     : float(miou),
            "OA"       : float(oa),
            "per_class": per_class,
        }

    def print_results(self, class_names=None):
        res = self.compute()
        print(f"\n{'─'*45}")
        print(f"  mIoU : {res['mIoU']*100:.2f}%")
        print(f"  OA   : {res['OA']*100:.2f}%")
        print(f"{'─'*45}")
        for c, iou_val in res["per_class"].items():
            name = class_names[c] if class_names else f"class_{c}"
            print(f"  {name:30s}: {iou_val*100:.2f}%")
        print(f"{'─'*45}\n")
