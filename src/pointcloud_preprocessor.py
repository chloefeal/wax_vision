from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import open3d as o3d
import trimesh


class PointCloudPreprocessor:
    def __init__(self, cfg: Dict):
        self.cfg = cfg

    def mesh_to_points(self, stl_path: str, sample_points: int, mesh_scale: float = 1.0) -> np.ndarray:
        mesh = trimesh.load_mesh(stl_path)
        if mesh_scale != 1.0:
            mesh.apply_scale(mesh_scale)
        pts, _ = trimesh.sample.sample_surface(mesh, sample_points)
        return pts.astype(np.float64)

    def preprocess(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        voxel_size = float(self.cfg["voxel_size"])
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

        nb_neighbors = int(self.cfg["outlier_nb_neighbors"])
        std_ratio = float(self.cfg["outlier_std_ratio"])
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)

        normal_k = int(self.cfg["normal_k"])
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=normal_k))

        pts = np.asarray(pcd.points)
        normals = np.asarray(pcd.normals)
        return pts, normals
