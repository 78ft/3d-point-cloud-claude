"""
Visualisation Utilities
========================
Provides:
  1. visualize_point_cloud  — coloured 3-D point cloud rendering (Open3D).
  2. visualize_rule_embeddings — t-SNE / UMAP embedding plot (matplotlib).
  3. visualize_pseudo_label_quality — before/after refinement comparison.
"""

import numpy as np
from typing import Dict, List, Optional


# ── Colour palettes ──────────────────────────────────────────────────────────

# SemanticKITTI 20-class colour map (BGR → RGB converted)
KITTI_COLORS = np.array([
    [0,   0,   0  ],  # 0  unlabeled
    [245, 150, 100],  # 1  car
    [245, 230, 100],  # 2  bicycle
    [150, 60,  30 ],  # 3  motorcycle
    [180, 30,  80 ],  # 4  truck
    [255, 0,   0  ],  # 5  other-vehicle
    [30,  30,  255],  # 6  person
    [200, 40,  255],  # 7  bicyclist
    [90,  30,  150],  # 8  motorcyclist
    [255, 0,   255],  # 9  road
    [255, 150, 255],  # 10 parking
    [75,  0,   75 ],  # 11 sidewalk
    [75,  0,   175],  # 12 other-ground
    [0,   200, 255],  # 13 building
    [50,  120, 255],  # 14 fence
    [0,   175, 0  ],  # 15 vegetation
    [0,   60,  135],  # 16 trunk
    [80,  240, 150],  # 17 terrain
    [150, 240, 255],  # 18 pole
    [0,   0,   255],  # 19 traffic-sign
], dtype=np.float32) / 255.0

# Unified 7-superclass colours for nuScenes
SUPER_COLORS = np.array([
    [50,  50,  50 ],  # 0 ignore
    [255, 200, 0  ],  # 1 ground
    [100, 100, 200],  # 2 structure
    [255, 100, 50 ],  # 3 two-wheel
    [200, 0,   0  ],  # 4 vehicle
    [0,   150, 255],  # 5 human
    [0,   200, 100],  # 6 vegetation
], dtype=np.float32) / 255.0


def visualize_point_cloud(
    pts        : np.ndarray,              # (N, 3)
    labels     : np.ndarray,              # (N,) int
    color_map  : Optional[np.ndarray] = None,  # (C, 3) RGB in [0,1]
    window_name: str = "Point Cloud",
    save_path  : Optional[str] = None,
):
    """
    Display or save a coloured point cloud using Open3D.

    Args:
        pts       : xyz coordinates (N, 3).
        labels    : per-point class index (N,).
        color_map : (C, 3) RGB array; defaults to KITTI_COLORS.
        save_path : if given, save screenshot to this path instead of showing.
    """
    try:
        import open3d as o3d
    except ImportError:
        print("open3d not installed — skipping visualisation.")
        return

    if color_map is None:
        color_map = KITTI_COLORS

    # Map labels to colours
    labels_clipped = np.clip(labels, 0, len(color_map) - 1)
    colors         = color_map[labels_clipped]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    if save_path is not None:
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False)
        vis.add_geometry(pcd)
        vis.update_renderer()
        vis.capture_screen_image(save_path)
        vis.destroy_window()
        print(f"Screenshot saved → {save_path}")
    else:
        o3d.visualization.draw_geometries([pcd], window_name=window_name)


def visualize_rule_embeddings(
    embeddings   : np.ndarray,      # (N, D) rule embedding vectors
    domain_labels: np.ndarray,      # (N,) 0 = source, 1 = target
    method       : str = "tsne",    # 'tsne' or 'umap'
    save_path    : Optional[str] = None,
    title        : str = "Rule Embedding Space",
):
    """
    2-D visualisation of rule embeddings from source and target domains.
    Used to verify that distillation reduces the embedding gap.

    Args:
        embeddings    : (N, D) numpy array of rule embeddings.
        domain_labels : (N,) int array; 0 = source, 1 = target.
        method        : Dimensionality reduction method.
        save_path     : Path to save figure (PNG). If None, shows interactively.
    """
    import matplotlib
    matplotlib.use("Agg" if save_path else "TkAgg")
    import matplotlib.pyplot as plt

    # Dimensionality reduction
    if method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, perplexity=30, random_state=42,
                       n_iter=1000)
    elif method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
        except ImportError:
            print("umap-learn not installed — falling back to t-SNE.")
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, perplexity=30, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")

    emb2d = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(8, 6))
    colours = ["#E74C3C", "#2ECC71"]  # source=red, target=green
    labels  = ["Source (SemanticKITTI)", "Target (nuScenes)"]

    for d in [0, 1]:
        mask = domain_labels == d
        ax.scatter(emb2d[mask, 0], emb2d[mask, 1],
                   c=colours[d], label=labels[d],
                   alpha=0.6, s=15, linewidths=0)

    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xlabel("Dim 1"); ax.set_ylabel("Dim 2")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Embedding plot saved → {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_pseudo_label_quality(
    pts             : np.ndarray,   # (N, 3)
    labels_before   : np.ndarray,   # (N,) pseudo before refinement
    labels_after    : np.ndarray,   # (N,) pseudo after refinement
    labels_gt       : Optional[np.ndarray] = None,  # (N,) ground truth
    save_dir        : Optional[str] = None,
):
    """
    Side-by-side comparison of pseudo-labels before and after refinement.
    Saves three PNGs (before / after / GT) to save_dir.
    """
    import os
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    pairs = [
        (labels_before, "before_refinement.png"),
        (labels_after,  "after_refinement.png"),
    ]
    if labels_gt is not None:
        pairs.append((labels_gt, "ground_truth.png"))

    for lbl, fname in pairs:
        path = os.path.join(save_dir, fname) if save_dir else None
        visualize_point_cloud(pts, lbl, save_path=path,
                              window_name=fname.replace(".png", ""))
