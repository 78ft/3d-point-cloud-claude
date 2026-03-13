"""
SemanticKITTI Dataset Loader
Source domain: 64-beam Velodyne HDL-64E LiDAR, 19 semantic classes.

Directory layout expected:
    dataset/
      sequences/
        00/ ... 21/
          velodyne/   *.bin  (float32: x,y,z,intensity)
          labels/     *.label (uint32: lower-16bit=semantic, upper-16bit=instance)
          calib.txt
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple

# ── Label remapping: 34 raw classes → 19 train classes ─────────────────────
SEMANTIC_KITTI_REMAP = {
    0: 0,   # unlabeled
    1: 0,   # outlier
    10: 1,  # car
    11: 2,  # bicycle
    13: 5,  # bus → other-vehicle
    15: 3,  # motorcycle
    16: 5,  # on-rails → other-vehicle
    18: 4,  # truck
    20: 5,  # other-vehicle
    30: 6,  # person
    31: 7,  # bicyclist
    32: 8,  # motorcyclist
    40: 9,  # road
    44: 10, # parking
    48: 11, # sidewalk
    49: 12, # other-ground
    50: 13, # building
    51: 14, # fence
    52: 0,  # other-structure
    60: 9,  # lane-marking → road
    70: 15, # vegetation
    71: 16, # trunk
    72: 17, # terrain
    80: 18, # pole
    81: 19, # traffic-sign
    99: 0,  # other-object
    252: 1, 253: 7, 254: 6, 255: 8, 256: 5, 257: 5, 258: 4, 259: 5,
}

CLASS_NAMES = [
    "unlabeled", "car", "bicycle", "motorcycle", "truck",
    "other-vehicle", "person", "bicyclist", "motorcyclist", "road",
    "parking", "sidewalk", "other-ground", "building", "fence",
    "vegetation", "trunk", "terrain", "pole", "traffic-sign",
]

# Sequences used for train / val
TRAIN_SEQUENCES = ["00","01","02","03","04","05","06","07","09","10"]
VAL_SEQUENCES   = ["08"]
TEST_SEQUENCES  = ["11","12","13","14","15","16","17","18","19","20","21"]


class SemanticKITTIDataset(Dataset):
    """
    PyTorch Dataset for SemanticKITTI.

    Args:
        root      : Path to `dataset/sequences/` directory.
        split     : One of 'train', 'val', 'test'.
        voxel_size: Voxel downsampling size (metres). 0 = no downsampling.
        max_points: Hard cap on number of points per scan (random subsampling).
        augment   : Apply random flip / rotation / jitter when True.
        return_sp : Return pre-computed superpoint IDs if cache exists.
    """

    NUM_CLASSES = 20  # 0..19, class 0 = unlabeled (ignored in metrics)

    def __init__(
        self,
        root: str,
        split: str = "train",
        voxel_size: float = 0.05,
        max_points: int = 120_000,
        augment: bool = True,
        return_sp: bool = False,
    ):
        super().__init__()
        self.root       = root
        self.split      = split
        self.voxel_size = voxel_size
        self.max_points = max_points
        self.augment    = augment and (split == "train")
        self.return_sp  = return_sp

        # Build remap look-up table (LUT) as numpy array for speed
        self._lut = np.zeros(65536, dtype=np.int32)
        for raw, train in SEMANTIC_KITTI_REMAP.items():
            self._lut[raw] = train

        seqs = {"train": TRAIN_SEQUENCES, "val": VAL_SEQUENCES,
                "test": TEST_SEQUENCES}[split]

        self.scan_files  : List[str] = []
        self.label_files : List[str] = []
        self.sp_files    : List[Optional[str]] = []

        for seq in seqs:
            velo_dir  = os.path.join(root, seq, "velodyne")
            label_dir = os.path.join(root, seq, "labels")
            sp_dir    = os.path.join(root, seq, "superpoints")

            bins = sorted(f for f in os.listdir(velo_dir) if f.endswith(".bin"))
            for b in bins:
                stem = b[:-4]
                self.scan_files.append(os.path.join(velo_dir, f"{stem}.bin"))
                lbl_path = os.path.join(label_dir, f"{stem}.label")
                self.label_files.append(lbl_path if os.path.exists(lbl_path) else None)
                sp_path = os.path.join(sp_dir, f"{stem}.npy")
                self.sp_files.append(sp_path if os.path.exists(sp_path) else None)

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _load_bin(path: str) -> np.ndarray:
        """Load a Velodyne .bin file → (N, 4) float32 [x,y,z,intensity]."""
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        return pts

    def _remap_labels(self, raw: np.ndarray) -> np.ndarray:
        """Map raw uint32 semantic IDs to 0..19 train IDs."""
        sem = raw & 0xFFFF          # lower 16 bits = semantic class
        return self._lut[sem].astype(np.int64)

    @staticmethod
    def _voxel_downsample(pts: np.ndarray, voxel_size: float
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simple voxel downsampling: keep one point per voxel (first encountered).
        Returns (downsampled_pts, original_indices).
        """
        coords = np.floor(pts[:, :3] / voxel_size).astype(np.int64)
        # Encode as a single integer key
        offset = coords.min(axis=0)
        coords -= offset
        shape  = coords.max(axis=0) + 1
        keys   = coords[:, 0] * shape[1] * shape[2] \
               + coords[:, 1] * shape[2] \
               + coords[:, 2]
        _, unique_idx = np.unique(keys, return_index=True)
        return pts[unique_idx], unique_idx

    @staticmethod
    def _augment(pts: np.ndarray) -> np.ndarray:
        """Random flip (X-axis) + yaw rotation + per-point jitter."""
        # Random flip along X
        if np.random.rand() > 0.5:
            pts[:, 0] *= -1
        # Random yaw rotation [−π, π]
        angle = np.random.uniform(-np.pi, np.pi)
        c, s  = np.cos(angle), np.sin(angle)
        R     = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        pts[:, :3] = pts[:, :3] @ R.T
        # Per-point Gaussian jitter
        pts[:, :3] += np.random.randn(*pts[:, :3].shape).astype(np.float32) * 0.01
        return pts

    # ── Dataset interface ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.scan_files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 1. Load raw points
        pts = self._load_bin(self.scan_files[idx])          # (N,4)

        # 2. Voxel downsample
        if self.voxel_size > 0:
            pts, keep_idx = self._voxel_downsample(pts, self.voxel_size)
        else:
            keep_idx = np.arange(len(pts))

        # 3. Hard cap
        if len(pts) > self.max_points:
            sel      = np.random.choice(len(pts), self.max_points, replace=False)
            pts      = pts[sel]
            keep_idx = keep_idx[sel]

        # 4. Augmentation
        if self.augment:
            pts = self._augment(pts)

        # 5. Load & remap labels
        labels = np.zeros(len(pts), dtype=np.int64)
        if self.label_files[idx] is not None:
            raw    = np.fromfile(self.label_files[idx], dtype=np.uint32)
            raw    = raw[keep_idx]
            labels = self._remap_labels(raw)

        # 6. Superpoint IDs (optional)
        sp_ids = np.full(len(pts), -1, dtype=np.int64)
        if self.return_sp and self.sp_files[idx] is not None:
            sp_all = np.load(self.sp_files[idx])
            sp_ids = sp_all[keep_idx]

        sample = {
            "points"       : torch.from_numpy(pts[:, :3]).float(),    # (N,3)
            "intensity"    : torch.from_numpy(pts[:, 3:4]).float(),   # (N,1)
            "labels"       : torch.from_numpy(labels).long(),         # (N,)
            "superpoint_ids": torch.from_numpy(sp_ids).long(),        # (N,)
            "scan_path"    : self.scan_files[idx],
        }
        return sample
