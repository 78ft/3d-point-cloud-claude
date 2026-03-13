"""
Superpoint Generation & Superpoint Graph Construction
=====================================================
Implements:
  1. Lightweight VCCS-style superpoint segmentation on raw point clouds.
  2. Superpoint graph (nodes = superpoints, edges = spatial adjacency).
  3. Node feature extraction per superpoint (geometry + intensity stats).

All functions operate on numpy arrays for CPU-friendly offline preprocessing.
Results are cached as .npy files alongside the raw scans.
"""

import os
import numpy as np
from typing import Dict, List, Optional, Tuple

# ── Geometry helpers ────────────────────────────────────────────────────────

def estimate_normals(pts: np.ndarray, k: int = 30) -> np.ndarray:
    """
    Estimate per-point normals via PCA on k-nearest neighbours.

    Returns
    -------
    normals : (N, 3) float32, unit vectors oriented toward sensor origin.
    """
    from sklearn.neighbors import NearestNeighbors
    N = len(pts)
    normals = np.zeros((N, 3), dtype=np.float32)

    nbrs = NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(pts[:, :3])
    _, indices = nbrs.kneighbors(pts[:, :3])   # (N, k)

    for i in range(N):
        neighbours = pts[indices[i], :3]       # (k, 3)
        mu = neighbours.mean(axis=0)
        cov = (neighbours - mu).T @ (neighbours - mu) / k
        eigvals, eigvecs = np.linalg.eigh(cov)
        n = eigvecs[:, 0]                      # smallest eigenvalue → normal
        # Orient toward sensor (origin)
        if n @ (-pts[i, :3]) < 0:
            n = -n
        normals[i] = n
    return normals


def compute_curvature(pts: np.ndarray, k: int = 30) -> np.ndarray:
    """
    Estimate per-point curvature as the smallest PCA eigenvalue ratio.

    Returns
    -------
    curvature : (N,) float32, in [0, 1].
    """
    from sklearn.neighbors import NearestNeighbors
    N = len(pts)
    curv = np.zeros(N, dtype=np.float32)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(pts[:, :3])
    _, indices = nbrs.kneighbors(pts[:, :3])

    for i in range(N):
        neighbours = pts[indices[i], :3]
        mu = neighbours.mean(axis=0)
        cov = (neighbours - mu).T @ (neighbours - mu) / k
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        total = eigvals.sum()
        curv[i] = eigvals[0] / (total + 1e-8)   # smallest / total
    return curv


# ── VCCS-style superpoint segmentation ─────────────────────────────────────

def vccs_superpoint_segmentation(
    pts       : np.ndarray,
    intensity : np.ndarray,
    normals   : np.ndarray,
    curvature : np.ndarray,
    seed_res  : float = 1.5,   # seed voxel resolution (metres)
    voxel_res : float = 0.10,  # point voxel resolution (metres)
    w_spatial : float = 1.0,
    w_normal  : float = 4.0,
    w_reflect : float = 0.5,
    w_curv    : float = 1.0,
    min_size  : int   = 50,
    max_size  : int   = 2000,
) -> np.ndarray:
    """
    Grow superpoints by region-growing from spatially distributed seeds.

    Parameters
    ----------
    pts       : (N, 3) xyz coordinates.
    intensity : (N,)   LiDAR reflectance.
    normals   : (N, 3) unit normal vectors.
    curvature : (N,)   per-point curvature.
    seed_res  : Seed spacing (metres).  Controls number of seeds.
    voxel_res : Minimum grow-step distance (metres).

    Returns
    -------
    sp_ids : (N,) int32  — superpoint label per point (-1 = unassigned).
    """
    from sklearn.neighbors import NearestNeighbors

    N = len(pts)
    sp_ids = np.full(N, -1, dtype=np.int32)

    # 1. Generate seeds on a regular grid in XY
    xy     = pts[:, :2]
    x_min, y_min = xy.min(axis=0)
    x_max, y_max = xy.max(axis=0)
    xs = np.arange(x_min, x_max, seed_res)
    ys = np.arange(y_min, y_max, seed_res)
    seeds = []
    nbrs  = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(pts[:, :3])
    for x in xs:
        for y in ys:
            z_approx = pts[:, 2].mean()
            _, idx = nbrs.kneighbors([[x, y, z_approx]])
            seeds.append(int(idx[0, 0]))
    seeds = list(set(seeds))   # de-duplicate

    # 2. Region growing per seed
    grow_nbrs = NearestNeighbors(
        radius=voxel_res * 3, algorithm="kd_tree"
    ).fit(pts[:, :3])

    intensity_norm = (intensity - intensity.min()) / (intensity.ptp() + 1e-8)
    curv_norm      = (curvature - curvature.min()) / (curvature.ptp() + 1e-8)

    for sp_id, seed_pt in enumerate(seeds):
        if sp_ids[seed_pt] != -1:
            continue
        queue   = [seed_pt]
        members = []
        sp_ids[seed_pt] = sp_id

        while queue:
            p = queue.pop(0)
            members.append(p)
            if len(members) >= max_size:
                break

            indices = grow_nbrs.radius_neighbors(
                pts[p:p+1, :3], return_distance=False
            )[0]

            for q in indices:
                if sp_ids[q] != -1:
                    continue
                # Compute grow cost
                d_spatial = np.linalg.norm(pts[p, :3] - pts[q, :3])
                d_normal  = 1.0 - abs(float(normals[p] @ normals[q]))
                d_reflect = abs(float(intensity_norm[p]) - float(intensity_norm[q]))
                d_curv    = abs(float(curv_norm[p]) - float(curv_norm[q]))

                cost = (w_spatial * d_spatial
                        + w_normal  * d_normal
                        + w_reflect * d_reflect
                        + w_curv    * d_curv)

                if cost < (w_spatial + w_normal * 0.3):
                    sp_ids[q] = sp_id
                    queue.append(q)

        # Reject too-small superpoints
        if len(members) < min_size:
            sp_ids[np.array(members)] = -1

    # Assign remaining unassigned points to nearest superpoint
    unassigned = np.where(sp_ids == -1)[0]
    assigned   = np.where(sp_ids != -1)[0]
    if len(unassigned) > 0 and len(assigned) > 0:
        nn = NearestNeighbors(n_neighbors=1).fit(pts[assigned, :3])
        _, idx = nn.kneighbors(pts[unassigned, :3])
        sp_ids[unassigned] = sp_ids[assigned[idx[:, 0]]]

    return sp_ids


# ── Superpoint graph construction ───────────────────────────────────────────

def build_superpoint_graph(
    pts      : np.ndarray,
    sp_ids   : np.ndarray,
    normals  : np.ndarray,
    intensity: np.ndarray,
    curvature: np.ndarray,
    adj_radius: float = 2.0,    # adjacency threshold (metres)
) -> Dict:
    """
    Build a superpoint graph from per-point superpoint assignments.

    Returns
    -------
    graph : dict with keys:
        'node_features' : (S, F)  per-superpoint feature vectors.
        'edge_index'    : (2, E)  COO sparse edge indices.
        'edge_attr'     : (E, D)  per-edge feature vectors.
        'sp_ids'        : (N,)    point-to-superpoint mapping.
        'num_nodes'     : int     S (number of superpoints).
    """
    unique_sps = np.unique(sp_ids)
    S          = len(unique_sps)
    sp_remap   = {old: new for new, old in enumerate(unique_sps)}

    # Re-index superpoints to [0, S)
    sp_ids_new = np.vectorize(sp_remap.get)(sp_ids)

    # ── Node features ──────────────────────────────────────────────────────
    # Per-superpoint aggregation of geometric statistics (17-dim, sensor-agnostic)
    node_feats = np.zeros((S, 17), dtype=np.float32)
    centroids  = np.zeros((S, 3),  dtype=np.float32)

    for s in range(S):
        mask = sp_ids_new == s
        p    = pts[mask, :3]           # (k, 3)
        n    = normals[mask]           # (k, 3)
        inten= intensity[mask]         # (k,)
        curv = curvature[mask]         # (k,)

        centroid     = p.mean(axis=0)
        centroids[s] = centroid

        # Planarity / linearity / sphericity via eigenvalues
        if len(p) >= 3:
            cov = np.cov(p.T)
            eig = np.sort(np.linalg.eigvalsh(cov))[::-1]  # descending
            eig = np.maximum(eig, 0.0)
            total = eig.sum() + 1e-8
            planarity  = (eig[1] - eig[2]) / total
            linearity  = (eig[0] - eig[1]) / total
            sphericity = eig[2] / total
        else:
            planarity = linearity = sphericity = 0.0

        node_feats[s] = np.concatenate([
            centroid,                      # 3  xyz
            n.mean(axis=0),                # 3  mean normal
            n.std(axis=0),                 # 3  normal std
            [curv.mean()],                 # 1  mean curvature
            [p[:, 2].mean()],              # 1  mean height
            [p[:, 2].std()],               # 1  height std
            [len(p) / 2000.0],             # 1  relative density
            [planarity],                   # 1  planarity
            [linearity],                   # 1  linearity
            [sphericity],                  # 1  sphericity
            [inten.mean()],                # 1  mean intensity
        ])

    # ── Edge construction (spatial adjacency) ─────────────────────────────
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(radius=adj_radius, algorithm="kd_tree")
    nn.fit(centroids)
    adj = nn.radius_neighbors_graph(centroids, mode="connectivity")
    rows, cols = adj.nonzero()

    # Keep only i < j then symmetrise for undirected graph
    mask = rows < cols
    rows, cols = rows[mask], cols[mask]

    # Edge features: [dist, normal_angle, Δheight, Δintensity, Δcurvature]
    edge_attr = []
    for r, c in zip(rows, cols):
        dist        = float(np.linalg.norm(centroids[r] - centroids[c]))
        n_angle     = float(1.0 - abs(node_feats[r, 3:6] @ node_feats[c, 3:6]))
        dh          = float(abs(node_feats[r, 10] - node_feats[c, 10]))
        d_inten     = float(abs(node_feats[r, 16] - node_feats[c, 16]))
        d_curv      = float(abs(node_feats[r, 9]  - node_feats[c, 9]))
        edge_attr.append([dist, n_angle, dh, d_inten, d_curv])

    # Symmetrise edge index
    src = np.concatenate([rows, cols])
    dst = np.concatenate([cols, rows])
    ea  = np.array(edge_attr, dtype=np.float32) if edge_attr else np.zeros((0, 5), dtype=np.float32)
    ea  = np.concatenate([ea, ea], axis=0) if len(ea) > 0 else ea

    return {
        "node_features": node_feats.astype(np.float32),   # (S, 17)
        "edge_index"   : np.stack([src, dst], axis=0),    # (2, E)
        "edge_attr"    : ea,                               # (E, 5)
        "sp_ids"       : sp_ids_new.astype(np.int32),     # (N,)
        "centroids"    : centroids,                        # (S, 3)
        "num_nodes"    : S,
    }


# ── Offline preprocessing pipeline ─────────────────────────────────────────

def preprocess_scan(
    pts      : np.ndarray,
    intensity: np.ndarray,
    out_sp   : Optional[str] = None,
    out_graph: Optional[str] = None,
    seed_res : float = 1.5,
    adj_radius: float = 2.0,
) -> Dict:
    """
    Full preprocessing pipeline for one scan:
        1. Normal estimation
        2. Curvature estimation
        3. Superpoint segmentation
        4. Superpoint graph construction

    Args:
        pts      : (N, 3) float32 xyz.
        intensity: (N,)   float32 reflectance.
        out_sp   : Path to save superpoint IDs (.npy). Optional.
        out_graph: Path to save graph dict (.npz). Optional.

    Returns:
        graph dict (same as build_superpoint_graph).
    """
    print("  Estimating normals …")
    normals   = estimate_normals(pts, k=30)
    print("  Estimating curvature …")
    curvature = compute_curvature(pts, k=30)
    print("  Segmenting superpoints …")
    sp_ids    = vccs_superpoint_segmentation(
        pts, intensity, normals, curvature, seed_res=seed_res
    )
    print(f"  → {len(np.unique(sp_ids))} superpoints")
    print("  Building superpoint graph …")
    graph     = build_superpoint_graph(
        pts, sp_ids, normals, intensity, curvature, adj_radius=adj_radius
    )

    if out_sp is not None:
        os.makedirs(os.path.dirname(out_sp), exist_ok=True)
        np.save(out_sp, graph["sp_ids"])
    if out_graph is not None:
        os.makedirs(os.path.dirname(out_graph), exist_ok=True)
        np.savez_compressed(out_graph, **graph)

    return graph


# ── CLI entry-point ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Quick smoke-test with random data.
    Usage:  python -m datasets.superpoint_utils
    """
    rng = np.random.default_rng(42)
    N   = 5000
    pts = rng.uniform(-20, 20, (N, 3)).astype(np.float32)
    pts[:, 2] = rng.uniform(-1, 2, N).astype(np.float32)   # mostly flat
    intensity  = rng.uniform(0, 1, N).astype(np.float32)

    graph = preprocess_scan(pts, intensity)
    print(f"Nodes: {graph['num_nodes']}, Edges: {graph['edge_index'].shape[1]}")
    print(f"Node feature shape: {graph['node_features'].shape}")
    print(f"Edge attr shape   : {graph['edge_attr'].shape}")
