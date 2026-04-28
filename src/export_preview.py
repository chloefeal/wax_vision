from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

import numpy as np
import open3d as o3d

from io_utils import ensure_parent_dir, load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export preview point cloud for GUI inspection")
    parser.add_argument("--config", default="config.yaml", help="config path")
    parser.add_argument("--debug-json", default=None, help="debug result json path")
    parser.add_argument(
        "--output-ply",
        default="./output/preview_points.ply",
        help="output preview ply path",
    )
    return parser.parse_args()


def load_debug_items(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("items", [])


def build_preview_cloud(items: List[Dict[str, Any]]) -> o3d.geometry.PointCloud:
    pts: List[np.ndarray] = []
    colors: List[np.ndarray] = []

    center_color = np.array([0.0, 1.0, 0.0], dtype=np.float64)  # green
    red_color = np.array([1.0, 0.0, 0.0], dtype=np.float64)  # red

    for item in items:
        center = np.array(item["center"], dtype=np.float64)
        red_points = np.array(item["red_points"], dtype=np.float64)
        if center.shape == (3,):
            pts.append(center)
            colors.append(center_color)
        for rp in red_points:
            if rp.shape == (3,):
                pts.append(rp)
                colors.append(red_color)

    cloud = o3d.geometry.PointCloud()
    if not pts:
        return cloud
    cloud.points = o3d.utility.Vector3dVector(np.vstack(pts))
    cloud.colors = o3d.utility.Vector3dVector(np.vstack(colors))
    return cloud


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    debug_json_path = args.debug_json or cfg["output"]["debug_json_path"]
    items = load_debug_items(debug_json_path)

    cloud = build_preview_cloud(items)
    ensure_parent_dir(args.output_ply)
    o3d.io.write_point_cloud(args.output_ply, cloud, write_ascii=True)
    print(f"Exported preview point cloud: {args.output_ply}")
    print("Color legend: red=peak points, green=center points")


if __name__ == "__main__":
    main()
