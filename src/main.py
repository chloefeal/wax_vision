from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Any, Dict, List

from domain import CandidateResult
from io_utils import load_yaml, write_csv, write_json
from pipeline import run_pipeline


def to_csv_rows(results: List[CandidateResult]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in results:
        row = {
            "candidate_id": r.candidate_id,
            "X": round(r.xyzab["X"], 6),
            "Y": round(r.xyzab["Y"], 6),
            "Z": round(r.xyzab["Z"], 6),
            "A": round(r.xyzab["A"], 6),
            "B": round(r.xyzab["B"], 6),
            "score": round(r.score, 6),
        }
        rows.append(row)
    return rows


def to_debug_json(results: List[CandidateResult]) -> Dict[str, Any]:
    payload = {"items": []}
    for r in results:
        payload["items"].append(
            {
                "candidate_id": r.candidate_id,
                "center": r.center.tolist(),
                "normal": r.normal.tolist(),
                "red_points": r.red_points.tolist(),
                "xyzab": r.xyzab,
                "score": r.score,
            }
        )
    payload["count"] = len(payload["items"])
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STL point-cloud auto teach demo")
    parser.add_argument("--config", default="config.yaml", help="config path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    results = run_pipeline(cfg)

    csv_rows = to_csv_rows(results)
    write_csv(
        cfg["output"]["csv_path"],
        rows=csv_rows,
        fieldnames=["candidate_id", "X", "Y", "Z", "A", "B", "score"],
    )
    write_json(cfg["output"]["debug_json_path"], to_debug_json(results))

    print(f"Finished. detected={len(results)}")
    print(f"CSV: {cfg['output']['csv_path']}")
    print(f"Debug JSON: {cfg['output']['debug_json_path']}")


if __name__ == "__main__":
    main()
