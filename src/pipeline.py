from __future__ import annotations

from typing import Dict, List

from claw_cluster import ClawClusterDetector
from domain import CandidateResult
from geometry import compute_xyzab, fit_plane_normal, quality_score
from peak_extractor import ClawPeakExtractor
from pointcloud_preprocessor import PointCloudPreprocessor


class AutoTeachPipeline:
    def __init__(self, config: Dict):
        self.config = config
        self.preprocessor = PointCloudPreprocessor(config["preprocess"])
        self.cluster_detector = ClawClusterDetector(config["candidate_detection"])
        self.peak_extractor = ClawPeakExtractor(config["peak_extraction"])

    def run(self) -> List[CandidateResult]:
        pts0 = self.preprocessor.mesh_to_points(
            stl_path=self.config["input"]["stl_path"],
            sample_points=int(self.config["preprocess"]["sample_points"]),
            mesh_scale=float(self.config["input"].get("mesh_scale", 1.0)),
        )
        points, _normals = self.preprocessor.preprocess(pts0)
        clusters = self.cluster_detector.detect(points)

        results: List[CandidateResult] = []
        for cluster in clusters:
            region = cluster.points_from(points)
            if len(region) < 3:
                continue
            red = self.peak_extractor.extract_three_red_points(region)
            center = red.mean(axis=0)
            normal = fit_plane_normal(red)
            pose = compute_xyzab(center=center, normal=normal)
            score = quality_score(red)
            results.append(
                CandidateResult(
                    candidate_id=cluster.cluster_id,
                    center=center,
                    normal=normal,
                    red_points=red,
                    xyzab=pose,
                    score=score,
                )
            )
        return results


def run_pipeline(config: Dict) -> List[CandidateResult]:
    return AutoTeachPipeline(config).run()
