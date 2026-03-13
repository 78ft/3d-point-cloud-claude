"""
Dataset factory.
"""
from .semantic_kitti import SemanticKITTIDataset
from .nuscenes_lidar  import NuScenesLiDARDataset


def build_dataset(cfg: dict, split: str):
    """
    Build a dataset from a config dict.

    Config keys:
        name       : 'semantickitti' | 'nuscenes'
        root       : dataset root directory
        voxel_size : float
        max_points : int
        augment    : bool
        return_sp  : bool
        # nuScenes only:
        version    : str  (e.g. 'v1.0-trainval')
    """
    name = cfg["name"].lower()
    common = dict(
        root       = cfg["root"],
        split      = split,
        voxel_size = cfg.get("voxel_size", 0.05),
        max_points = cfg.get("max_points", 120_000),
        augment    = cfg.get("augment", split == "train"),
        return_sp  = cfg.get("return_sp", False),
    )
    if name == "semantickitti":
        return SemanticKITTIDataset(**common)
    if name == "nuscenes":
        return NuScenesLiDARDataset(version=cfg.get("version", "v1.0-trainval"), **common)
    raise ValueError(f"Unknown dataset: {name}")
