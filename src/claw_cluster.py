from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.cluster import DBSCAN

from domain import ClawCluster


class ClawClusterDetector:
    def __init__(self, cfg: Dict):
        self.cfg = cfg

    def detect(self, points: np.ndarray) -> List[ClawCluster]:
        z = points[:, 2]
        z_th = np.percentile(z, float(self.cfg["top_percentile"]))
        top_idx = np.where(z >= z_th)[0]
        top_pts = points[top_idx]
        if len(top_pts) == 0:
            return []

        model = DBSCAN(
            eps=float(self.cfg["dbscan_eps"]),
            min_samples=int(self.cfg["dbscan_min_samples"]),
        )
        labels = model.fit_predict(top_pts)

        clusters: List[ClawCluster] = []
        for lb in sorted(set(labels)):
            if lb < 0:
                continue
            c_idx = np.where(labels == lb)[0]
            if len(c_idx) < 8:
                continue
            clusters.append(ClawCluster(cluster_id=len(clusters), point_indices=top_idx[c_idx]))

        max_clusters = int(self.cfg["max_clusters"])
        return clusters[:max_clusters]
