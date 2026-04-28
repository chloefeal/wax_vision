from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def normalize(v: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return v.copy()
    return v / n


def fit_plane_normal(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    n = vh[-1]
    return normalize(n)


def pca_axes(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    return eigvecs[:, order]


def pick_three_points_by_angle(points: np.ndarray, center: np.ndarray, axis_z: np.ndarray) -> np.ndarray:
    """
    以局部平面+角度均分思想，从候选峰值点中稳定挑选3点。
    """
    axis_z = normalize(axis_z)
    tmp = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(np.dot(tmp, axis_z)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0], dtype=float)
    axis_x = normalize(np.cross(tmp, axis_z))
    axis_y = normalize(np.cross(axis_z, axis_x))

    rel = points - center
    px = rel @ axis_x
    py = rel @ axis_y
    angles = np.arctan2(py, px)
    radii = np.sqrt(px ** 2 + py ** 2)

    chosen: List[int] = []
    for target in np.array([-2.0 * math.pi / 3.0, 0.0, 2.0 * math.pi / 3.0]):
        delta = np.abs(np.angle(np.exp(1j * (angles - target))))
        score = delta + 0.05 * (1.0 / (radii + 1e-6))
        idx = int(np.argmin(score))
        chosen.append(idx)

    chosen = list(dict.fromkeys(chosen))
    if len(chosen) < 3:
        remaining = [i for i in np.argsort(radii)[::-1] if i not in chosen]
        chosen.extend(remaining[: 3 - len(chosen)])
    return points[chosen[:3]]


def compute_xyzab(center: np.ndarray, normal: np.ndarray) -> Dict[str, float]:
    """
    将目标中心点+法向转成X,Y,Z,A,B。
    A/B这里采用工程上常见定义：
    - A: 绕X轴旋转角(roll)
    - B: 绕Y轴旋转角(pitch)
    """
    z_axis = normalize(normal)
    base_z = np.array([0.0, 0.0, 1.0], dtype=float)

    if np.linalg.norm(np.cross(base_z, z_axis)) < 1e-9:
        rot = Rotation.identity() if np.dot(base_z, z_axis) > 0 else Rotation.from_euler("x", math.pi)
    else:
        rot_axis = normalize(np.cross(base_z, z_axis))
        angle = float(np.arccos(np.clip(np.dot(base_z, z_axis), -1.0, 1.0)))
        rot = Rotation.from_rotvec(rot_axis * angle)

    roll_x, pitch_y, _yaw_z = rot.as_euler("xyz", degrees=True)
    return {
        "X": float(center[0]),
        "Y": float(center[1]),
        "Z": float(center[2]),
        "A": float(roll_x),
        "B": float(pitch_y),
    }


def quality_score(points3: np.ndarray) -> float:
    if points3.shape[0] != 3:
        return 0.0
    d01 = np.linalg.norm(points3[0] - points3[1])
    d12 = np.linalg.norm(points3[1] - points3[2])
    d20 = np.linalg.norm(points3[2] - points3[0])
    ds = np.array([d01, d12, d20], dtype=float)
    if ds.mean() < 1e-6:
        return 0.0
    cv = ds.std() / (ds.mean() + 1e-6)
    return float(max(0.0, 1.0 - cv))
