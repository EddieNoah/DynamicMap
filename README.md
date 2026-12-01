# DynamicMap

DynamicMap implements crowdsourced RGB-D map maintenance for indoor scene matching. It builds a metric prior map, registers RGB-D routes, estimates occupancy and free-space evidence from depth, and fuses evidence into a persistent voxel map.

The source accompanies *A Method for Updating RGB-D Maps with Crowdsourced Data Using Visibility Analysis and Bayesian Fusion*.

## Repository layout

| Directory | Contents |
| --- | --- |
| [apps/map_maintenance/](apps/map_maintenance/) | Build a prior map, update it with RGB-D routes, and export or merge map representations |
| [apps/localization/](apps/localization/) | Visual localization and localization replay against a prior map |
| [apps/diagnostics/](apps/diagnostics/) | Matching benchmarks and replay tools for registration and change detection |
| [src/mapping/](src/mapping/) | RGB-D reconstruction and route fusion, observation evidence, and persistent map updates |
| [src/](src/) and [include/](include/) | SLAM, frame input, geometry and shared C++ interfaces |
| [configs/](configs/) | TorWIC camera, depth and IMU settings |
| [tools/](tools/) | TorWIC trajectory conversion and coordinate transforms |
| [tests/](tests/) | C++ regression test sources |
| [third_party/](third_party/) | Bundled DBoW2, g2o and Sophus dependencies |
| [vocabulary/](vocabulary/) | Runtime vocabulary setup |

## Build

Dependencies are a C++14 compiler, CMake 3.x (3.20 or newer for the commands below), OpenCV 4, Eigen 3, Pangolin, Boost filesystem and serialization, PCL 1.10 or later (common, I/O and registration), and OpenSSL development headers and libraries. The tree includes DBoW2, g2o and the Sophus headers. RealSense support is optional and defaults to off.

The tested system uses Ubuntu 20.04, GCC 9.4, CMake 3.26, OpenCV 4.8, PCL 1.10, Boost 1.80 and Pangolin 0.6. If CMake cannot find a locally installed dependency, set `CMAKE_PREFIX_PATH` or the corresponding `OpenCV_DIR`, `PCL_DIR` or `Pangolin_DIR` variable. Use the same Boost installation for PCL and DynamicMap where possible.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target room_mapping rgbd_prior_rebuild belief_map_export -j 3

Executables are placed in `build/bin`.

## Get the vocabulary and inputs

Follow the [vocabulary setup](vocabulary/README.md) to place the extracted ORB-SLAM3 vocabulary at `vocabulary/ORBvoc.txt`.

- [TorWIC-SLAM](https://github.com/Viky397/TorWICDataset#download-torwic-slam-dataset) provides the June 15 and October 12, 2022 Aisle sequences. Use `image_left` with `depth_left` or `image_right` with `depth_right`. The supplied camera configurations use millimetre depth.

## Build and update a map on TorWIC

This short test uses the left camera on the June 15 reference route and the October 12 query route. Each run processes frames 100–329 using the dataset timestamps. Replace the dataset path with the location of your downloaded data and run from the repository root.

```bash
torwic_root=$(realpath "/path/to/TorWIC SLAM Dataset")
ref="$torwic_root/Jun.15,2022/Aisle_CW_Run_2"
query="$torwic_root/Oct.12,2022/Aisle_CW"
work=$(mktemp -d)
mkdir -p "$work/prior"
tool="$PWD/build/bin/room_mapping"
vocabulary="$PWD/vocabulary/ORBvoc.txt"
settings="$PWD/configs/torwic/rgbd_left.yaml"

(
  cd "$work/prior" || exit 1
  ROOM_MAPPING_VIEWER=0 ROOM_MAPPING_START_FRAME=100 ROOM_MAPPING_END_FRAME=330 \
    "$tool" "$vocabulary" "$settings" "$ref/image_left" map.pcd \
    --rgbd "$ref/depth_left" --timestamps "$ref/frame_times.txt" 0.05
) || exit 1

cp -a "$work/prior" "$work/updated"
(
  cd "$work/updated" || exit 1
  ROOM_MAPPING_VIEWER=0 ROOM_MAPPING_START_FRAME=100 ROOM_MAPPING_END_FRAME=330 \
    "$tool" "$vocabulary" "$settings" "$query/image_left" map.pcd \
    --rgbd "$query/depth_left" --timestamps "$query/frame_times.txt" \
    --update 0.05 oct12_aisle_cw 8.0 1.0 1 0
) || exit 1
```

These commands run with the viewer disabled. Images are naturally sorted, so paired folders must agree in frame count and order. The update modifies the map and its associated state in the output directory. Run these commands from the respective map directories, using a relative map filename. The map repository then records relative paths to the alignment sidecar and prior-route archive, so each copied directory keeps its own state. Keep the voxel size consistent while updating the same map.

To jointly initialize from several **pre-change** routes, apply the update command to each additional reference route with `ROOM_MAPPING_RGBD_PRIOR_FUSION=1` and a unique `ROOM_MAPPING_RGBD_ROUTE_ID`. Turn off prior fusion for post-change queries. The source ID passed to `--update` identifies an acquisition run. Use the same ID when processing multiple streams from one run.

To use the right camera, select `configs/torwic/rgbd_right.yaml` and the matching RGB and depth folders. To use inertial measurements, select the corresponding `configs/torwic/rgbd_imu_*.yaml` settings and add `--imu` with the path to the matching camera’s IMU file before the initial voxel size or the `--update` flag. Timestamps and IMU samples must share a time base.

Use `map.pcd` for the committed dense map. Keep the `map_alignment.pcd` sidecar and `map_belief_repo/` together with it when continuing updates. Inspect the run log to verify whether route validation accepted the update.

## Evaluation utilities

The utilities use NumPy. Use `tools/convert_torwic_trajectory.py` to convert TorWIC ground-truth poses into the selected camera frame. Use `tools/transform_point_cloud.py` to apply an existing 4×4 transform to a map or point cloud.

```bash
python3 tools/convert_torwic_trajectory.py \
  --trajectory "$ref/traj_gt.txt" \
  --calibration "$torwic_root/calibrations.txt" \
  --camera left --key timestamp --output "$work/torwic_left_gt.txt"
```


This package contains implementation and evaluation utilities. The commands above illustrate the program interface. Numerical comparison to the manuscript also depends on experiment-specific configurations, alignment and evaluation regions.

See [third-party notices](THIRD_PARTY_NOTICES.md).
