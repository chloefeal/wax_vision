from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.cluster import DBSCAN

from geometry import fit_plane_normal, pick_three_points_by_angle


class ClawPeakExtractor:
    def __init__(self, cfg: Dict):
        self.cfg = cfg

    def extract_three_red_points(self, candidate_points: np.ndarray) -> np.ndarray:
        # 限制点数，避免个别异常候选区过大导致聚类过慢
        max_n = int(self.cfg["max_points_per_candidate"])
        if len(candidate_points) > max_n:
            step = max(1, len(candidate_points) // max_n)
            candidate_points = candidate_points[::step][:max_n]

        local_z = candidate_points[:, 2]
        z_th = np.percentile(local_z, float(self.cfg["local_top_percentile"]))
        peak = candidate_points[local_z >= z_th]
        if len(peak) < 3:
            order = np.argsort(local_z)[::-1]
            return candidate_points[order[:3]]

        db = DBSCAN(
            eps=float(self.cfg["peak_dbscan_eps"]),
            min_samples=int(self.cfg["peak_dbscan_min_samples"]),
        )
        labels = db.fit_predict(peak)

        centers = []
        for lb in sorted(set(labels)):
            if lb < 0:
                continue
            sub = peak[labels == lb]
            if len(sub) == 0:
                continue
            centers.append(sub.mean(axis=0))

        if len(centers) >= 3:
            centers = np.array(centers)
            c = centers.mean(axis=0)
            n = fit_plane_normal(centers)
            return pick_three_points_by_angle(centers, c, n)

        c = peak.mean(axis=0)
        n = fit_plane_normal(peak)
        return pick_three_points_by_angle(peak, c, n)
