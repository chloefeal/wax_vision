# STL自动示教系统详细设计

## 1. 模块设计

## 1.1 `src/main.py`
- 责任：
  - 读取配置
  - 调用总流水线
  - 导出CSV/JSON结果
- 输入：`config.yaml`
- 输出：
  - `output/teach_points.csv`
  - `output/debug_result.json`

## 1.2 `src/pipeline.py`
- 责任：
  - 串联点云处理与特征识别核心算法
- 主要函数：
  - `mesh_to_points()`：STL采样为点云
  - `preprocess()`：去噪、下采样、法向估计
  - `detect_candidates()`：候选镶爪区域识别
  - `extract_three_red_points()`：每个候选区提取3个关键峰点
  - `run_pipeline()`：执行全流程并返回结构化结果

## 1.3 `src/geometry.py`
- 责任：
  - 几何计算与位姿解算
- 主要函数：
  - `fit_plane_normal()`：拟合局部法向
  - `pick_three_points_by_angle()`：按角度均分策略挑选3点
  - `compute_xyzab()`：由中心点和法向解算五轴参数
  - `quality_score()`：三点几何一致性评分

## 1.4 `src/io_utils.py`
- 责任：
  - 配置读取与结果落盘（CSV/JSON）

## 2. 算法详细流程

1. **STL读取**
   - 使用 `trimesh.load_mesh()` 读取网格。
   - 采用 `sample_surface()` 均匀采样为点云。

2. **预处理**
   - 体素下采样，控制点数与平滑噪声。
   - 统计离群点移除，减少孤立噪声。
   - KNN法向估计，为后续姿态求解提供几何基础。

3. **候选区域检测**
   - 对点云按 `Z` 方向做分位阈值（如前8%高点）。
   - 对高点集进行 DBSCAN 聚类。
   - 每个聚类视为一个候选镶爪区域。

4. **三红点提取**
   - 在候选区内再次按局部高度取峰值点。
   - 对峰值点聚类获得峰簇中心；不足3簇则回退到角度法。
   - 用局部法向构建平面坐标，按角度均分稳定选出3点。

5. **五轴解算**
   - 3点均值作为中心 `X,Y,Z`。
   - 3点拟合法向作为姿态方向。
   - 法向相对基准轴（Z轴）映射为 `A,B`（示例定义为X/Y欧拉角）。

6. **质量评估**
   - 根据三点边长一致性计算置信分值 `score`。
   - 分数低的候选点可送人工复核。

## 3. 配置参数设计

核心参数集中在 `config.yaml`：

- `preprocess.sample_points`：采样点数
- `preprocess.voxel_size`：下采样粒度
- `candidate_detection.top_percentile`：候选区高度阈值
- `candidate_detection.dbscan_eps/min_samples`：候选聚类参数
- `peak_extraction.local_top_percentile`：局部峰值阈值
- `peak_extraction.peak_dbscan_*`：峰值聚类参数

通过参数化方式，适配不同蜡件尺寸和扫描质量。

## 4. 错误处理与降级策略

- STL读取失败：记录错误并终止任务。
- 候选区为空：输出空结果并标记需人工示教。
- 候选区点数不足：跳过该区域并记录日志。
- 三点提取失败：回退到“最高点排序取3点”。
- 评分低于阈值：打标 `manual_review=true`（可在下一版加字段）。

## 5. 性能设计建议

- 通过 `voxel_size` 和 `sample_points` 控制复杂度。
- 采用候选区局部计算，避免全局重算。
- 后续可将候选区并行处理（多进程/线程）。
- 生产环境建议迁移关键计算到 C++ 模块。

## 6. 与运动控制卡集成建议

- 建立独立适配层：`controller_adapter`。
- 标准输出字段：
  - `task_id`
  - `candidate_id`
  - `X,Y,Z,A,B`
  - `score`
  - `timestamp`
- 通信方式：优先厂商SDK；无SDK时使用TCP/串口协议桥接。
