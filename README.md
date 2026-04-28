# STL Automatic Teaching System (Reference Implementation)

This project is a reference implementation for jewelry wax setting auto-teaching:

- Input: `STL` point-cloud/mesh file from laser scanner.
- Process: candidate claw region detection -> three peak points extraction -> normal and pose solving.
- Output: five-axis data `X Y Z A B` for motion controller.

## 1. Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/main.py --config config.yaml
```

Generated files:

- `output/teach_points.csv`
- `output/debug_result.json`
- `output/preview_points.ply` (optional, for GUI verification)

Preview export for CloudCompare:

```bash
python src/export_preview.py --config config.yaml
```

Then open both files in CloudCompare:

- `sample/input.stl`
- `output/preview_points.ply`

Color legend in preview:

- red: extracted peak points (`red_points`)
- green: computed center points (`center`)

Interactive preview in Python (Open3D window):

```bash
python src/preview.py --config config.yaml
```

Optional arguments:

- `--stl`: override STL path
- `--debug-json`: override debug json path
- `--normal-scale`: normal arrow length, default `1.2`

Curvature heatmap preview (for claw highlight debugging):

```bash
python src/curvature_preview.py --config config.yaml --k 40
```

Optional arguments:

- `--k`: neighbors for local curvature estimate
- `--clip-percentile`: robust upper clip for heatmap normalization, default `99`
- `--normal-scale`: normal arrow length, default `1.2`

## 2. Core Data Flow

1. Read STL mesh and sample point cloud (`trimesh`).
2. Denoise/downsample/normal estimation (`open3d`).
3. Detect top candidate regions by percentile + DBSCAN.
4. Extract local top peaks and identify 3 red points.
5. Compute center + normal and convert to `X Y Z A B`.
6. Export to CSV/JSON for controller integration.

## 3. Project Structure

```text
stl_auto_teach/
  config.yaml
  requirements.txt
  README.md
  docs/
    architecture_cn.md
    detailed_design_cn.md
  src/
    main.py
    domain.py
    io_utils.py
    geometry.py
    pointcloud_preprocessor.py
    claw_cluster.py
    peak_extractor.py
    pipeline.py
```

## 4. Notes

- This code is an engineering baseline for POC and small-scale deployment.
- Production line deployment should add:
  - hand-eye calibration management
  - controller protocol adapter
  - quality gate and fallback to manual review
  - online monitoring and traceability
