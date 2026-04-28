from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class ClawCluster:
    cluster_id: int
    point_indices: np.ndarray

    def points_from(self, all_points: np.ndarray) -> np.ndarray:
        return all_points[self.point_indices]


@dataclass
class CandidateResult:
    candidate_id: int
    center: np.ndarray
    normal: np.ndarray
    red_points: np.ndarray
    xyzab: Dict[str, float]
    score: float
