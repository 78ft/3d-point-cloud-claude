"""
scripts/preprocess_superpoints.py
===================================
Offline preprocessing script:
  1. Load raw point cloud scans from SemanticKITTI or nuScenes.
  2. Compute normals, curvature, superpoint IDs (VCCS).
  3. Build superpoint graphs.
  4. Cache results alongside the raw data.

Usage:
  # Preprocess SemanticKITTI
  python scripts/preprocess_superpoints.py \
      --dataset semantickitti \
      --root /data/SemanticKITTI/dataset/sequences \
      --split train

  # Preprocess nuScenes (requires nuscenes-devkit)
  python scripts/preprocess_superpoints.py \
      --dataset nuscenes \
      --root /data/nuScenes \
      --split train
"""

import argparse
import os
import sys
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.superpoint_utils import preprocess_scan
from datasets.semantic_kitti   import (SemanticKITTIDataset,
                                        TRAIN_SEQUENCES, VAL_SEQUENCES)


def process_semantickitti(root: str, split: str, seed_res: float,
                           adj_radius: float, overwrite: bool):
    seqs = TRAIN_SEQUENCES if split == "train" else VAL_SEQUENCES
    for seq in seqs:
        velo_dir = os.path.join(root, seq, "velodyne")
        sp_dir   = os.path.join(root, seq, "superpoints")
        gr_dir   = os.path.join(root, seq, "sp_graphs")

        bins = sorted(f for f in os.listdir(velo_dir) if f.endswith(".bin"))
        print(f"\nSequence {seq}: {len(bins)} scans")

        for b in tqdm(bins, desc=f"seq {seq}"):
            stem    = b[:-4]
            sp_path = os.path.join(sp_dir, f"{stem}.npy")
            gr_path = os.path.join(gr_dir, f"{stem}.npz")

            if not overwrite and os.path.exists(sp_path):
                continue

            raw = np.fromfile(
                os.path.join(velo_dir, b), dtype=np.float32
            ).reshape(-1, 4)
            pts       = raw[:, :3]
            intensity = raw[:, 3]

            preprocess_scan(
                pts, intensity,
                out_sp   = sp_path,
                out_graph= gr_path,
                seed_res = seed_res,
                adj_radius=adj_radius,
            )


def process_nuscenes(root: str, split: str, version: str,
                     seed_res: float, adj_radius: float, overwrite: bool):
    try:
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.splits import create_splits_scenes
    except ImportError:
        raise ImportError("pip install nuscenes-devkit")

    nusc       = NuScenes(version=version, dataroot=root, verbose=False)
    splits     = create_splits_scenes()
    scene_set  = set(splits["train"] if split == "train" else splits["val"])
    sp_dir     = os.path.join(root, "superpoints", version)
    gr_dir     = os.path.join(root, "sp_graphs",   version)

    samples = [s for s in nusc.sample
               if nusc.get("scene", s["scene_token"])["name"] in scene_set]
    print(f"Processing {len(samples)} nuScenes samples …")

    for sample in tqdm(samples):
        sd    = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        token = sd["token"]
        sp_path = os.path.join(sp_dir, f"{token}.npy")
        gr_path = os.path.join(gr_dir, f"{token}.npz")

        if not overwrite and os.path.exists(sp_path):
            continue

        raw = np.fromfile(
            os.path.join(root, sd["filename"]), dtype=np.float32
        ).reshape(-1, 5)
        pts       = raw[:, :3]
        intensity = raw[:, 3]

        preprocess_scan(
            pts, intensity,
            out_sp   = sp_path,
            out_graph= gr_path,
            seed_res = seed_res,
            adj_radius=adj_radius,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",    choices=["semantickitti", "nuscenes"],
                   required=True)
    p.add_argument("--root",       required=True)
    p.add_argument("--split",      default="train",
                   choices=["train", "val"])
    p.add_argument("--version",    default="v1.0-trainval",
                   help="nuScenes version string")
    p.add_argument("--seed_res",   type=float, default=1.5,
                   help="Superpoint seed resolution (metres)")
    p.add_argument("--adj_radius", type=float, default=2.0,
                   help="Superpoint graph edge radius (metres)")
    p.add_argument("--overwrite",  action="store_true",
                   help="Recompute even if cache exists")
    args = p.parse_args()

    if args.dataset == "semantickitti":
        process_semantickitti(args.root, args.split, args.seed_res,
                              args.adj_radius, args.overwrite)
    else:
        process_nuscenes(args.root, args.split, args.version,
                         args.seed_res, args.adj_radius, args.overwrite)

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()
