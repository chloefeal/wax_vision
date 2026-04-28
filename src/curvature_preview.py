from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Tuple

import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors

from io_utils import load_yaml
from pointcloud_preprocessor import PointCloudPreprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open3D curvature heatmap preview")
    parser.add_argument("--config", default="config.yaml", help="config path")
    parser.add_argument("--stl", default=None, help="override stl path")
    parser.add_argument("--debug-json", default=None, help="override debug result path")
    parser.add_argument("--k", type=int, default=40, help="kNN neighbors for curvature")
    parser.add_argument(
        "--clip-percentile",
        type=float,
        default=99.0,
        help="upper percentile clip for robust heatmap normalization",
    )
    parser.add_argument("--normal-scale", type=float, default=1.2, help="normal arrow length in model unit")
    return parser.parse_args()


def load_debug_items(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("items", [])


def build_detection_points(items: List[Dict[str, Any]]) -> o3d.geometry.PointCloud:
    points: List[np.ndarray] = []
    colors: List[np.ndarray] = []
    red = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    green = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for item in items:
        center = np.asarray(item.get("center", []), dtype=np.float64)
        if center.shape == (3,):
            points.append(center)
            colors.append(green)
        for rp in item.get("red_points", []):
            p = np.asarray(rp, dtype=np.float64)
            if p.shape == (3,):
                points.append(p)
                colors.append(red)

    cloud = o3d.geometry.PointCloud()
    if points:
        cloud.points = o3d.utility.Vector3dVector(np.vstack(points))
        cloud.colors = o3d.utility.Vector3dVector(np.vstack(colors))
    return cloud


def build_normal_lines(items: List[Dict[str, Any]], scale: float) -> o3d.geometry.LineSet:
    line_points: List[np.ndarray] = []
    lines: List[List[int]] = []
    line_colors: List[np.ndarray] = []
    cyan = np.array([0.0, 1.0, 1.0], dtype=np.float64)

    for item in items:
        center = np.asarray(item.get("center", []), dtype=np.float64)
        normal = np.asarray(item.get("normal", []), dtype=np.float64)
        if center.shape != (3,) or normal.shape != (3,):
            continue
        n_norm = np.linalg.norm(normal)
        if n_norm < 1e-8:
            continue
        end = center + (normal / n_norm) * scale
        idx = len(line_points)
        line_points.append(center)
        line_points.append(end)
        lines.append([idx, idx + 1])
        line_colors.append(cyan)

    line_set = o3d.geometry.LineSet()
    if line_points:
        line_set.points = o3d.utility.Vector3dVector(np.vstack(line_points))
        line_set.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
        line_set.colors = o3d.utility.Vector3dVector(np.vstack(line_colors))
    return line_set


def estimate_curvature(points: np.ndarray, k: int) -> np.ndarray:
    if len(points) < 4:
        return np.zeros(len(points), dtype=np.float64)
    k = max(4, min(k, len(points)))
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="kd_tree")
    nbrs.fit(points)
    indices = nbrs.kneighbors(points, return_distance=False)

    curv = np.zeros(len(points), dtype=np.float64)
    for i, nn_idx in enumerate(indices):
        patch = points[nn_idx]
        centered = patch - patch.mean(axis=0, keepdims=True)
        cov = centered.T @ centered / max(len(patch) - 1, 1)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.clip(eigvals, 0.0, None)
        denom = float(eigvals.sum())
        curv[i] = float(eigvals[0] / (denom + 1e-12))
    return curv


def heatmap_colorize(values: np.ndarray, clip_percentile: float) -> Tuple[np.ndarray, float, float]:
    if len(values) == 0:
        return np.empty((0, 3), dtype=np.float64), 0.0, 0.0
    lo = float(np.min(values))
    hi = float(np.percentile(values, clip_percentile))
    if hi <= lo:
        hi = lo + 1e-12
    t = np.clip((values - lo) / (hi - lo), 0.0, 1.0)

    # Simple 4-stop colormap: blue -> cyan -> yellow -> red
    c0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c1 = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    c2 = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    c3 = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    colors = np.zeros((len(values), 3), dtype=np.float64)
    m0 = t <= 1.0 / 3.0
    m1 = (t > 1.0 / 3.0) & (t <= 2.0 / 3.0)
    m2 = t > 2.0 / 3.0

    if np.any(m0):
        u = t[m0] * 3.0
        colors[m0] = (1.0 - u)[:, None] * c0 + u[:, None] * c1
    if np.any(m1):
        u = (t[m1] - 1.0 / 3.0) * 3.0
        colors[m1] = (1.0 - u)[:, None] * c1 + u[:, None] * c2
    if np.any(m2):
        u = (t[m2] - 2.0 / 3.0) * 3.0
        colors[m2] = (1.0 - u)[:, None] * c2 + u[:, None] * c3
    return colors, lo, hi


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    stl_path = args.stl or cfg["input"]["stl_path"]
    debug_json_path = args.debug_json or cfg["output"]["debug_json_path"]

    pre = PointCloudPreprocessor(cfg["preprocess"])
    pts0 = pre.mesh_to_points(
        stl_path=stl_path,
        sample_points=int(cfg["preprocess"]["sample_points"]),
        mesh_scale=float(cfg["input"].get("mesh_scale", 1.0)),
    )
    points, _normals = pre.preprocess(pts0)

    curvature = estimate_curvature(points, args.k)
    colors, vmin, vmax = heatmap_colorize(curvature, args.clip_percentile)
    heat_cloud = o3d.geometry.PointCloud()
    heat_cloud.points = o3d.utility.Vector3dVector(points)
    heat_cloud.colors = o3d.utility.Vector3dVector(colors)

    mesh = o3d.io.read_triangle_mesh(stl_path)
    if mesh.is_empty():
        raise RuntimeError(f"failed to load STL mesh: {stl_path}")
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.35, 0.35, 0.35])

    items = load_debug_items(debug_json_path)
    det_points = build_detection_points(items)
    normal_lines = build_normal_lines(items, args.normal_scale)

    print(f"Loaded STL: {stl_path}")
    print(f"Preprocessed points: {len(points)}")
    print(f"Curvature kNN: k={args.k}, range=[{vmin:.6g}, {vmax:.6g}] (clip p={args.clip_percentile})")
    print(f"Loaded candidates: {len(items)} from {debug_json_path}")
    print("Color legend: heatmap point cloud=curvature, red=peak points, green=center points, cyan=normal")

    o3d.visualization.draw_geometries(
        [mesh, heat_cloud, det_points, normal_lines],
        window_name="Wax Vision Curvature Preview",
        width=1600,
        height=960,
        mesh_show_back_face=True,
    )


if __name__ == "__main__":
    main()
