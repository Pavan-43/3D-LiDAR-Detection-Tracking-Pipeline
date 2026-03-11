# 3D LiDAR Object Detection & Tracking Pipeline

A real-time 3D LiDAR perception pipeline for detecting and tracking objects using point cloud data. Built from scratch with **ROS2 Humble**, **C++17**, and **PCL**, evaluated on the **KITTI** benchmark.

> **Pavan Yarlagadda** | M.S. Robotics, University at Buffalo
> [LinkedIn](https://linkedin.com/in/YOUR_LINK) | [Portfolio](YOUR_PORTFOLIO_URL)

---

<!-- Add your GIF here: record with `peek` (sudo apt install peek) -->
<!-- ![Pipeline Demo](docs/demo.gif) -->

## Architecture

```
KITTI Player ──▶ Preprocessing ──▶ Ground Removal ──▶ Clustering ──▶ BBox Fitting ──▶ Tracking
  (.bin→PC2)    (Voxel+Passthru)    (RANSAC)        (Euclidean)      (PCA)        (Kalman+Hungarian)
  ~120K pts      ~25K pts           Ground/Obstacle   Object blobs    Oriented 3D   Persistent IDs
                                    separation        + validation    bounding boxes + velocity
```

Each stage is a **separate ROS2 C++ node** communicating via topics — modular, testable, and production-style.

## Results

### Detection Performance (KITTI, 500 frames)

| IoU Threshold | Precision | Recall | F1 Score |
|:---:|:---:|:---:|:---:|
| 0.3 | 54.9% | 74.2% | 63.1% |
| 0.5 | 30.5% | 40.1% | 34.6% |
| 0.7 | 4.3% | 5.7% | 4.9% |

### Tracking Performance (CLEAR MOT)

| Metric | Value |
|--------|:-----:|
| MOTP (Tracking Precision) | 61.4% |
| Precision | 34.6% |
| Recall | 38.7% |
| ID Switches | 2 |

### Pipeline Performance (HP Pavilion, i5, 16GB RAM)

| Node | Avg Latency | Description |
|------|:-----------:|-------------|
| KITTI Player | 2.1 ms | Read .bin + publish PointCloud2 |
| Preprocessing | 8.5 ms | Passthrough filter + Voxel grid |
| Ground Removal | 12.3 ms | RANSAC plane fitting (2 passes) |
| Clustering | 15.7 ms | Euclidean clustering + KD-tree |
| BBox Fitting | 3.2 ms | PCA oriented bounding boxes |
| Tracking | 1.8 ms | Kalman filter + Hungarian algorithm |
| **Total** | **43.6 ms** | **~23 FPS** |

## Key Features

- **6-node ROS2 pipeline** — modular architecture with configurable parameters via YAML
- **RANSAC ground segmentation** — iterative plane fitting with surface normal validation
- **Euclidean clustering** — KD-tree accelerated with physical size validation
- **PCA-based oriented bounding boxes** — tighter fits than axis-aligned boxes
- **Kalman filter tracking** — constant-velocity model with 6-DOF state [x, y, z, vx, vy, vz]
- **Hungarian algorithm** — optimal detection-to-track association with Mahalanobis distance
- **Real-time performance** — 23 FPS on laptop hardware

## Quick Start

### Prerequisites
```bash
# Ubuntu 22.04 + ROS2 Humble required
sudo apt install libpcl-dev ros-humble-pcl-conversions ros-humble-pcl-ros \
    ros-humble-perception-pcl ros-humble-visualization-msgs
pip3 install numpy matplotlib --break-system-packages
```

### Build
```bash
cd ~/lidar_pipeline_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### Run
```bash
ros2 launch lidar_pipeline_bringup pipeline.launch.py \
    data_dir:=/path/to/kitti/velodyne_points/data
```

### RViz2 Visualization
After launching, add these displays in RViz2 (Fixed Frame: `velodyne`):

| Topic | Type | Color |
|-------|------|-------|
| `/lidar/ground` | PointCloud2 | FlatColor Green, Alpha 0.3 |
| `/lidar/clusters` | PointCloud2 | RGB |
| `/lidar/tracked_objects` | MarkerArray | Auto (tracked boxes + velocity arrows) |

### Run Evaluation
```bash
python3 evaluation/evaluate_detection.py --max_frames 500
python3 evaluation/evaluate_tracking.py --max_frames 200
python3 evaluation/generate_plots.py
```

## Package Structure

```
lidar_pipeline_ws/src/
├── kitti_player/              # Reads KITTI .bin → publishes PointCloud2
│   ├── include/               # Header files
│   ├── src/                   # kitti_player_node.cpp
│   └── CMakeLists.txt
├── lidar_preprocessing/       # Voxel grid + passthrough filtering
├── ground_removal/            # RANSAC ground plane segmentation
├── object_clustering/         # Euclidean clustering with KD-tree
├── bbox_fitting/              # PCA oriented 3D bounding boxes
├── object_tracking/           # Kalman filter + Hungarian MOT
├── lidar_pipeline_bringup/    # Launch files + YAML configs
│   ├── launch/
│   └── config/
└── evaluation/                # Python eval scripts + plot generation
```

## Design Decisions

**Why RANSAC for ground removal?**
RANSAC is robust to outliers and handles non-flat terrain. The iterative 2-pass approach catches ground on slopes and curbs. Trade-off: ~12ms per frame (vs ~2ms for a simple height threshold), but significantly more accurate on real-world data.

**Why Euclidean clustering over DBSCAN?**
PCL's Euclidean clustering with KD-tree acceleration is deterministic and fast for structured LiDAR data (~25K points). DBSCAN handles varying point density better but adds complexity unnecessary for Velodyne-64 data with consistent density patterns.

**Why PCA for bounding box orientation?**
PCA naturally aligns boxes with elongated objects (vehicles) without class-specific assumptions. L-shape fitting would improve vehicle-specific accuracy, but PCA generalizes across all KITTI object classes (Car, Pedestrian, Cyclist).

**Why Kalman + Hungarian over DeepSORT?**
The classical approach is transparent, runs in <2ms, and requires no GPU. For this project, demonstrating understanding of state estimation and optimal assignment fundamentals is more valuable than achieving SOTA with a black-box model.

## Configurable Parameters

All parameters are exposed as ROS2 parameters and can be set via launch file or YAML config:

| Parameter | Default | Description |
|-----------|:-------:|-------------|
| `voxel_leaf_size` | 0.1 m | Voxel grid downsampling resolution |
| `x_min/x_max` | 0/70 m | Forward range of interest |
| `distance_threshold` | 0.2 m | RANSAC inlier distance threshold |
| `ransac_iterations` | 2 | Number of iterative RANSAC passes |
| `cluster_tolerance` | 0.5 m | Max inter-point distance for same cluster |
| `min/max_cluster_size` | 20/25000 | Valid cluster point count range |
| `max_association_dist` | 5.0 m | Max distance for track-detection matching |
| `confirm_hits` | 2 | Consecutive matches to confirm a track |
| `max_misses` | 8 | Consecutive misses before track deletion |
| `process_noise_pos/vel` | 0.5/1.0 | Kalman filter process noise |
| `measurement_noise` | 0.3 | Kalman filter measurement noise |

## Tech Stack

| Category | Tool |
|----------|------|
| OS | Ubuntu 22.04 LTS |
| Middleware | ROS2 Humble |
| Language | C++17, Python 3.10 |
| Point Clouds | PCL 1.12 |
| Linear Algebra | Eigen3 |
| Visualization | RViz2, matplotlib |
| Dataset | KITTI Vision Benchmark |
| Build System | colcon / CMake |

## License

MIT

## Acknowledgments

- [KITTI Vision Benchmark Suite](http://www.cvlibs.net/datasets/kitti/) — Geiger et al.
- [Point Cloud Library (PCL)](https://pointclouds.org/)
- University at Buffalo — M.S. Robotics Program
