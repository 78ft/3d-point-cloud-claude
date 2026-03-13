"""
nuScenes LiDAR Dataset Loader
Target domain: 32-beam Velodyne HDL-32E, 16 semantic classes.

Requires the official nuscenes-devkit:
    pip install nuscenes-devkit

Expected env variable (or pass via constructor):
    NUSCENES_ROOT=/path/to/nuscenes/
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional

# nuScenes lidarseg class names → unified 7-superclass mapping
NUSCENES_CLASS_NAMES = [
    "noise",          # 0  (ignored)
    "animal",         # 1
    "human.pedestrian.adult",        # 2
    "human.pedestrian.child",        # 3
    "human.pedestrian.construction_worker",  # 4
    "human.pedestrian.personal_mobility",    # 5
    "human.pedestrian.police_officer",       # 6
    "human.pedestrian.stroller",             # 7
    "human.pedestrian.wheelchair",           # 8
    "movable_object.barrier",        # 9
    "movable_object.debris",         # 10
    "movable_object.pushable_pullable",  # 11
    "movable_object.trafficcone",    # 12
    "static_object.bicycle_rack",   # 13
    "vehicle.bicycle",               # 14
    "vehicle.bus.bendy",             # 15
    "vehicle.bus.rigid",             # 16
    "vehicle.car",                   # 17
    "vehicle.construction",          # 18
    "vehicle.emergency.ambulance",   # 19
    "vehicle.emergency.police",      # 20
    "vehicle.motorcycle",            # 21
    "vehicle.trailer",               # 22
    "vehicle.truck",                 # 23
    "vehicle.ego",                   # 24
    "flat.driveable_surface",        # 25
    "flat.other",                    # 26
    "flat.sidewalk",                 # 27
    "flat.terrain",                  # 28
    "static.manmade",                # 29
    "static.other",                  # 30
    "static.vegetation",             # 31
    "vehicle.ego",                   # 32 (duplicate, kept for idx alignment)
]

# Remap nuScenes 32 classes → 7 unified superclasses (for cross-domain eval)
NUSCENES_TO_SUPER = {
    0: 0,   # noise      → ignore
    1: 0,   # animal     → ignore
    2: 5,   # pedestrian → human
    3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5,
    9: 0,   # barrier    → ignore
    10: 0, 11: 0, 12: 0, 13: 0,
    14: 3,  # bicycle    → two-wheel
    15: 4,  # bus        → vehicle
    16: 4, 17: 4, 18: 4, 19: 4, 20: 4,
    21: 3,  # motorcycle → two-wheel
    22: 4, 23: 4, 24: 0,
    25: 1,  # driveable  → ground
    26: 1, 27: 1, 28: 1,
    29: 2,  # manmade    → structure
    30: 2,
    31: 6,  # vegetation → vegetation
    32: 0,
}

SUPER_CLASS_NAMES = [
    "ignore", "ground", "structure", "two-wheel", "vehicle", "human", "vegetation"
]


class NuScenesLiDARDataset(Dataset):
    """
    PyTorch Dataset for nuScenes LiDAR semantic segmentation (lidarseg).

    Args:
        root      : Path to nuScenes dataset root (contains 'v1.0-trainval').
        split     : 'train' or 'val'.
        version   : nuScenes version string, e.g. 'v1.0-trainval'.
        voxel_size: Voxel downsampling resolution (metres). 0 = disabled.
        max_points: Maximum points per sample after downsampling.
        augment   : Apply geometric augmentation during training.
        return_sp : Return superpoint IDs from cache if available.
    """

    NUM_CLASSES = 7   # unified superclasses for cross-domain evaluation

    def __init__(
        self,
        root: str,
        split: str = "train",
        version: str = "v1.0-trainval",
        voxel_size: float = 0.05,
        max_points: int = 100_000,
        augment: bool = False,
        return_sp: bool = False,
    ):
        super().__init__()
        self.root       = root
        self.split      = split
        self.voxel_size = voxel_size
        self.max_points = max_points
        self.augment    = augment and (split == "train")
        self.return_sp  = return_sp

        # Build superclass LUT
        self._lut = np.zeros(256, dtype=np.int64)
        for raw, sup in NUSCENES_TO_SUPER.items():
            if raw < 256:
                self._lut[raw] = sup

        # Load nuScenes index via devkit
        try:
            from nuscenes.nuscenes import NuScenes
            from nuscenes.utils.splits import create_splits_scenes
        except ImportError as e:
            raise ImportError(
                "nuscenes-devkit not installed. Run: pip install nuscenes-devkit"
            ) from e

        nusc = NuScenes(version=version, dataroot=root, verbose=False)
        splits = create_splits_scenes()
        scene_names = splits["train"] if split == "train" else splits["val"]
        scene_set   = set(scene_names)

        self.samples: List[Dict] = []
        for sample in nusc.sample:
            scene = nusc.get("scene", sample["scene_token"])
            if scene["name"] not in scene_set:
                continue
            sd_token = sample["data"]["LIDAR_TOP"]
            sd = nusc.get("sample_data", sd_token)
            lidar_path = os.path.join(root, sd["filename"])

            # lidarseg annotation path
            lidarseg_path = None
            lidarseg_dir  = os.path.join(root, "lidarseg", version)
            seg_fname     = sd_token + "_lidarseg.bin"
            candidate     = os.path.join(lidarseg_dir, seg_fname)
            if os.path.exists(candidate):
                lidarseg_path = candidate

            # superpoint cache path
            sp_dir  = os.path.join(root, "superpoints", version)
            sp_path = os.path.join(sp_dir, sd_token + ".npy")

            self.samples.append({
                "lidar_path"   : lidar_path,
                "lidarseg_path": lidarseg_path,
                "sp_path"      : sp_path if os.path.exists(sp_path) else None,
                "token"        : sd_token,
            })

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _voxel_downsample(pts: np.ndarray, voxel_size: float):
        coords   = np.floor(pts[:, :3] / voxel_size).astype(np.int64)
        offset   = coords.min(axis=0)
        coords  -= offset
        shape    = coords.max(axis=0) + 1
        keys     = (coords[:, 0] * shape[1] * shape[2]
                    + coords[:, 1] * shape[2]
                    + coords[:, 2])
        _, idx   = np.unique(keys, return_index=True)
        return pts[idx], idx

    @staticmethod
    def _augment(pts: np.ndarray) -> np.ndarray:
        if np.random.rand() > 0.5:
            pts[:, 0] *= -1
        angle = np.random.uniform(-np.pi, np.pi)
        c, s  = np.cos(angle), np.sin(angle)
        R     = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        pts[:, :3] = pts[:, :3] @ R.T
        pts[:, :3] += np.random.randn(*pts[:, :3].shape).astype(np.float32) * 0.01
        return pts

    # ── Dataset interface ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        info = self.samples[idx]

        # Load .pcd.bin (nuScenes format: x,y,z,intensity,ring)
        pts = np.fromfile(info["lidar_path"], dtype=np.float32).reshape(-1, 5)
        pts = pts[:, :4]  # keep x,y,z,intensity

        # Voxel downsample
        if self.voxel_size > 0:
            pts, keep_idx = self._voxel_downsample(pts, self.voxel_size)
        else:
            keep_idx = np.arange(len(pts))

        # Hard cap
        if len(pts) > self.max_points:
            sel      = np.random.choice(len(pts), self.max_points, replace=False)
            pts      = pts[sel]
            keep_idx = keep_idx[sel]

        if self.augment:
            pts = self._augment(pts)

        # Labels (superclass)
        labels = np.zeros(len(pts), dtype=np.int64)
        if info["lidarseg_path"] is not None:
            raw    = np.fromfile(info["lidarseg_path"], dtype=np.uint8)
            raw    = raw[keep_idx]
            labels = self._lut[raw]

        # Superpoint IDs
        sp_ids = np.full(len(pts), -1, dtype=np.int64)
        if self.return_sp and info["sp_path"] is not None:
            sp_all = np.load(info["sp_path"])
            sp_ids = sp_all[keep_idx]

        return {
            "points"        : torch.from_numpy(pts[:, :3]).float(),
            "intensity"     : torch.from_numpy(pts[:, 3:4]).float(),
            "labels"        : torch.from_numpy(labels).long(),
            "superpoint_ids": torch.from_numpy(sp_ids).long(),
            "token"         : info["token"],
        }
