from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

import numpy as np
import open3d as o3d

from io_utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Open3D preview for STL and detection result")
    parser.add_argument("--config", default="config.yaml", help="config path")
    parser.add_argument("--stl", default=None, help="override stl path")
    parser.add_argument("--debug-json", default=None, help="override debug result path")
    parser.add_argument("--normal-scale", type=float, default=1.2, help="normal arrow length in model unit")
    return parser.parse_args()


def load_debug_items(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("items", [])


def build_points_cloud(items: List[Dict[str, Any]]) -> o3d.geometry.PointCloud:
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
        normal = normal / n_norm
        end = center + normal * scale

        start_idx = len(line_points)
        line_points.append(center)
        line_points.append(end)
        lines.append([start_idx, start_idx + 1])
        line_colors.append(cyan)

    line_set = o3d.geometry.LineSet()
    if line_points:
        line_set.points = o3d.utility.Vector3dVector(np.vstack(line_points))
        line_set.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
        line_set.colors = o3d.utility.Vector3dVector(np.vstack(line_colors))
    return line_set


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    stl_path = args.stl or cfg["input"]["stl_path"]
    debug_json_path = args.debug_json or cfg["output"]["debug_json_path"]

    mesh = o3d.io.read_triangle_mesh(stl_path)
    if mesh.is_empty():
        raise RuntimeError(f"failed to load STL mesh: {stl_path}")
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.75, 0.75, 0.75])

    items = load_debug_items(debug_json_path)
    cloud = build_points_cloud(items)
    normal_lines = build_normal_lines(items, args.normal_scale)

    print(f"Loaded STL: {stl_path}")
    print(f"Loaded candidates: {len(items)} from {debug_json_path}")
    print("Color legend: gray=mesh, red=peak points, green=center points, cyan=normal")

    o3d.visualization.draw_geometries(
        [mesh, cloud, normal_lines],
        window_name="Wax Vision Preview",
        width=1440,
        height=900,
        point_show_normal=False,
        mesh_show_back_face=True,
    )


if __name__ == "__main__":
    main()
