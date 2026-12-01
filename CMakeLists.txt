cmake_minimum_required(VERSION 3.10)
project(DynamicMap)

# Keep optimized builds debuggable, and honour an explicit build type.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()



message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# 编译器设置
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -O3")
option(DM_NATIVE_ARCH "Optimize for this machine (changes historical float replay)" OFF)
# PCL and Pangolin use the system's 16-byte Eigen ABI. Native AVX must not
# change that ABI in our C++14 containers or in the bundled g2o library.
add_definitions(-DEIGEN_MAX_ALIGN_BYTES=16 -DEIGEN_MAX_STATIC_ALIGN_BYTES=16)
if(DM_NATIVE_ARCH)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" DM_HAS_NATIVE_ARCH)
  if(DM_HAS_NATIVE_ARCH)
    add_compile_options(-march=native)
  endif()
endif()
option(DM_USE_CCACHE "Use ccache for incremental builds when available" ON)
if(DM_USE_CCACHE)
  find_program(DM_CCACHE_PROGRAM ccache)
  if(DM_CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER "${DM_CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${DM_CCACHE_PROGRAM}")
  endif()
endif()


# 替换原有的C++11检查代码
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-std=c++14" COMPILER_SUPPORTS_CXX14)
if(COMPILER_SUPPORTS_CXX14)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14")
  add_definitions(-DCOMPILEDWITHC14)
  message(STATUS "Using C++14 standard (required for PCL 1.10)")
else()
  message(FATAL_ERROR "Compiler does not support C++14! Please update your compiler (GCC >= 5.0, Clang >= 3.4)")
endif()

# CMake模块路径
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake_modules)

# 依赖库配置
# 1. OpenCV（兼容3.x/4.x）
find_package(OpenCV 4.0 REQUIRED)
if(NOT OpenCV_FOUND)
  find_package(OpenCV 3.0 REQUIRED)
endif()
message(STATUS "OpenCV version: ${OpenCV_VERSION}")

# 2. Eigen3
find_package(Eigen3 3.1.0 REQUIRED)

# 3. Pangolin（可视化）
find_package(Pangolin REQUIRED)

# 4. Boost（文件系统、序列化）
find_package(Boost REQUIRED COMPONENTS filesystem serialization)
if(Boost_FOUND)
  include_directories(${Boost_INCLUDE_DIRS})
  message(STATUS "Boost found: ${Boost_VERSION}")
  message(STATUS "Boost libraries: ${Boost_LIBRARIES}")  # 验证是否包含serialization库
else()
  message(FATAL_ERROR "Boost not found. Please install Boost libraries (filesystem + serialization).")
endif()

# 5. PCL（点云处理，新增核心配置）
# Locate PCL through the normal CMake package search. 
find_package(PCL 1.10 REQUIRED COMPONENTS common io registration)
if(PCL_FOUND)
  include_directories(${PCL_INCLUDE_DIRS})
  link_directories(${PCL_LIBRARY_DIRS})  # 显式添加PCL库路径
  add_definitions(${PCL_DEFINITIONS})
  message(STATUS "PCL version: ${PCL_VERSION}")
  message(STATUS "PCL libraries: ${PCL_LIBRARIES}")  # 验证是否包含pcl_io、pcl_common
else()
  message(FATAL_ERROR "PCL not found. Install with: sudo apt-get install libpcl-dev")
endif()

# Keep every target on the same Eigen headers.  Prefer the Eigen directory
# selected alongside PCL when it is available; using one path for DynamicMap
# and bundled g2o avoids class-layout mismatches when another Eigen installation
# is also present under /usr/local.
set(DYNAMICMAP_EIGEN_INCLUDE_DIR "${Eigen3_INCLUDE_DIRS}")
if(EIGEN3_INCLUDE_DIR)
  set(DYNAMICMAP_EIGEN_INCLUDE_DIR "${EIGEN3_INCLUDE_DIR}")
endif()
if(EIGEN_INCLUDE_DIR AND EXISTS "${EIGEN_INCLUDE_DIR}/Eigen/Core")
  set(DYNAMICMAP_EIGEN_INCLUDE_DIR "${EIGEN_INCLUDE_DIR}")
endif()
if(NOT DYNAMICMAP_EIGEN_INCLUDE_DIR OR
   NOT EXISTS "${DYNAMICMAP_EIGEN_INCLUDE_DIR}/Eigen/Core")
  message(FATAL_ERROR "Unable to determine the Eigen include directory")
endif()
set(G2O_EIGEN3_INCLUDE "${DYNAMICMAP_EIGEN_INCLUDE_DIR}" CACHE PATH
    "Eigen headers shared by DynamicMap and bundled g2o" FORCE)
message(STATUS "Shared Eigen include: ${DYNAMICMAP_EIGEN_INCLUDE_DIR}")

# 6. 可选：RealSense
option(USE_REALSENSE "Enable RealSense support" OFF)
if(USE_REALSENSE)
  find_package(realsense2)
  if(realsense2_FOUND)
    message(STATUS "RealSense SDK found")
  else()
    message(WARNING "RealSense SDK not found, disabling RealSense support")
    set(USE_REALSENSE OFF)
  endif()
endif()

# 包含目录
include_directories(
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/include/CameraModels
  ${PROJECT_SOURCE_DIR}/third_party/Sophus
  ${DYNAMICMAP_EIGEN_INCLUDE_DIR}
  ${Pangolin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}  # 新增：PCL头文件目录
)

# Keep the main shared library in the active build tree as well.  The source
# directory may be used by several historical build trees; sharing one
# `libDynamicMap.so` there can pair an executable with a different header/ABI.
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# 核心库（包含MapUpdater等点云相关代码）
add_library(${PROJECT_NAME} SHARED
src/System.cc
src/Tracking.cc
src/TrajectoryScaleCorrection.cc
src/FixedScaleImuInitializer.cc
src/FixedScaleImuCommit.cc
src/LocalMapping.cc
src/LoopClosing.cc
src/ORBextractor.cc
src/ORBmatcher.cc
src/FrameDrawer.cc
src/Converter.cc
src/MapPoint.cc
src/KeyFrame.cc
src/Atlas.cc
src/Map.cc
src/MapDrawer.cc
src/Optimizer.cc
src/NativeMapReprojection.cc
src/Frame.cc
src/KeyFrameDatabase.cc
src/Sim3Solver.cc
src/Viewer.cc
src/ImuTypes.cc
src/G2oTypes.cc
src/CameraModels/Pinhole.cpp
src/CameraModels/KannalaBrandt8.cpp
src/OptimizableTypes.cpp
src/MLPnPsolver.cpp
src/GeometricTools.cc
src/TwoViewReconstruction.cc
src/Config.cc
src/Settings.cc
src/FrameInput.cc
src/ImuInput.cc
src/VideoProcessor.cc
src/mapping/RgbdDenseMapper.cc
src/mapping/RgbdLocalPoseRefiner.cc
src/mapping/RgbdPriorRouteFusion.cc
src/mapping/MapUpdater.cc  # 包含PCL点云处理代码
src/LegacyMonoMapUpdate.cc # final whole SLAM map -> legacy registration -> voxel observations
src/PostScanMapAlignmentAdapter.cc # scan-end local-to-prior alignment gate
src/PostScanLocalMapSnapshot.cc # final geometry-audited immutable scan map
src/PostScanTrackReconstruction.cc # final-pose RGB tracks grouped by stable segment
src/PostScanPriorRematcher.cc # bounded prior-keyframe matches for final RGB tracks
src/PostScanReferenceChangeAudit.cc # independently supported old-landmark RGB evidence
src/PostScanMonoGeometryRefiner.cc # scan-end monocular RGB/IMU geometry conditioning
src/PostScanFrameSupport.cc # per-view support for reliable partial map fusion
src/PostScanAlignmentUncertainty.cc # conditional registration covariance
src/PostScanTrustedValidation.cc # independent old-map PnP verification of new points
src/PostScanAppearanceUpdate.cc # geometry-preserving old-landmark appearance learning
src/MapUpdateViewer.cc  # 增量地图更新可视化窗口
src/mapping/BeliefMap.cc        # 体素信任度主地图
src/mapping/BeliefMapMerger.cc  # log-odds Bayes 合并器
src/mapping/DeltaBuilder.cc     # 客户端 → ObservationDelta
src/VisualFeatureMap.cc # persistent sparse visual feature map
src/FeatureMapBeliefAdapter.cc # legacy belief merge for audited monocular features
src/VisualKeyframeIndex.cc # persistent keyframe descriptor retrieval sidecar
src/VisualDescriptorIndex.cc # runtime binary-descriptor coarse index
src/VisualLocalizer.cc  # prior-map PnP localization and quality gates
src/VisualTemporalMapTracker.cc # bounded RGB association cache for prior-map PnP
src/PoseWindowOptimizer.cc # experimental absolute/relative pose window
src/GlobalAnchorEstimator.cc # robust multi-frame local-to-global bridge
src/SessionSubmap.cc # delayed local-frame fallback feature submission
src/ExplorationSubmap.cc # value-only exploratory submap sidecar
src/RetroactiveSubmap.cc # posterior local-submap registration and trajectory backfill
src/MapVioBackend.cc # continuous metric VIO + persistent-map sliding-window backend
src/SparseRgbVoxelEvidence.cc # positive-only sparse RGB voxel audit
src/GroundTruthMapBuilder.cc # fixed-pose triangulation for ground-truth map building

# 头文件（保持不变）
include/System.h
include/Tracking.h
include/RelativeMapConstraint.h
include/LocalMapping.h
include/LoopClosing.h
include/ORBextractor.h
include/ORBmatcher.h
include/FrameDrawer.h
include/Converter.h
include/MapPoint.h
include/PostScanMapAlignmentAdapter.h
include/PostScanLocalMapSnapshot.h
include/PostScanTrackReconstruction.h
include/PostScanPriorRematcher.h
include/PostScanReferenceChangeAudit.h
include/PostScanFrameSupport.h
include/PostScanAlignmentUncertainty.h
include/PostScanTrustedValidation.h
include/PostScanAppearanceUpdate.h
include/KeyFrame.h
include/Atlas.h
include/Map.h
include/MapDrawer.h
include/Optimizer.h
include/Frame.h
include/KeyFrameDatabase.h
include/Sim3Solver.h
include/Viewer.h
include/ImuTypes.h
include/G2oTypes.h
include/CameraModels/GeometricCamera.h
include/CameraModels/Pinhole.h
include/CameraModels/KannalaBrandt8.h
include/OptimizableTypes.h
include/MLPnPsolver.h
include/GeometricTools.h
include/TwoViewReconstruction.h
include/SerializationUtils.h
include/Config.h
include/Settings.h
include/FrameInput.h
include/ImuInput.h
include/PcdIOUtils.h
include/MapUpdater.h
include/VideoProcessor.h
include/RgbdDenseMapper.h
include/RgbdLocalPoseRefiner.h
include/RgbdPriorRouteFusion.h
include/MapUpdateViewer.h
include/BeliefMap.h
include/BeliefMapMerger.h
include/ObservationDelta.h
include/DeltaBuilder.h
include/VisualFeatureMap.h
include/VisualKeyframeIndex.h
include/VisualDescriptorIndex.h
include/VisualLocalizer.h
include/GlobalAnchorEstimator.h
include/SessionSubmap.h
include/ExplorationSubmap.h
include/RetroactiveSubmap.h
include/SlamCoordinateReset.h
include/SparseRgbVoxelEvidence.h
include/GroundTruthMapBuilder.h
)

# 第三方库编译
add_subdirectory(third_party/g2o)
add_subdirectory(third_party/DBoW2)

# Keep generated third-party libraries inside this build tree.  Both bundled
# projects otherwise write into their source directories, allowing a Debug,
# Release, or another experiment build to silently replace the ABI used by an
# already-built DynamicMap binary.
set_target_properties(g2o PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/third_party/g2o/lib")
set_target_properties(DBoW2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/third_party/DBoW2/lib")

# 链接库（新增PCL库）
target_link_libraries(${PROJECT_NAME}
  # 1. 先链接基础库
  ${OpenCV_LIBS}
  ${EIGEN3_LIBS}
  ${Pangolin_LIBRARIES}
  
  # 2. 再链接Boost（serialization需在PCL前，PCL可能依赖Boost）
  ${Boost_FILESYSTEM_LIBRARY}
  ${Boost_SERIALIZATION_LIBRARY}  # 显式指定serialization库，避免自动查找遗漏
  
  # 3. 再链接PCL（确保io、common模块生效）
  ${PCL_COMMON_LIBRARIES}
  ${PCL_IO_LIBRARIES}
  ${PCL_REGISTRATION_LIBRARIES}  # 可选，若用ICP配准
  
  # 4. 最后链接第三方库和系统库
  DBoW2
  g2o
  -lcrypto  # 系统加密库
)

# 链接RealSense（如果启用）
if(USE_REALSENSE AND realsense2_FOUND)
  target_include_directories(${PROJECT_NAME} PRIVATE ${realsense2_INCLUDE_DIR})
  target_link_libraries(${PROJECT_NAME} ${realsense2_LIBRARY})
endif()

# 可执行程序
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(room_mapping
  apps/map_maintenance/room_mapping.cc
)
target_link_libraries(room_mapping
  ${PROJECT_NAME}  # 核心库（已包含Boost、PCL）
  ${PCL_LIBRARIES}  # 兜底：确保PCL生效
  ${Boost_LIBRARIES}  # 兜底：确保Boost生效
)

add_executable(rgbd_prior_rebuild
  apps/map_maintenance/rgbd_prior_rebuild.cc
)
target_link_libraries(rgbd_prior_rebuild
  ${PROJECT_NAME}
  ${PCL_LIBRARIES}
  ${Boost_LIBRARIES}
)

add_executable(belief_map_export
  apps/map_maintenance/belief_map_export.cc
)
target_link_libraries(belief_map_export
  ${PROJECT_NAME}
  ${PCL_LIBRARIES}
  ${Boost_LIBRARIES}
)

add_executable(visual_localization
  apps/localization/visual_localization.cc
)
target_link_libraries(visual_localization
  ${PROJECT_NAME}
  ${PCL_LIBRARIES}
  ${Boost_LIBRARIES}
)

add_executable(prior_localization_replay apps/localization/prior_localization_replay.cc)
target_link_libraries(prior_localization_replay ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
add_executable(localization_matching_benchmark apps/diagnostics/localization_matching_benchmark.cc)
target_link_libraries(localization_matching_benchmark ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
# Offline union of trusted, same-coordinate visual feature maps.  The tool
# rewrites the accompanying keyframe sidecars with the merged feature-index
# namespace, so the resulting .vmap/.kidx pair can be loaded directly by the
# normal visual-localization query path.
add_executable(visual_feature_map_merge
  apps/map_maintenance/visual_feature_map_merge.cc
)
target_link_libraries(visual_feature_map_merge
  ${PROJECT_NAME}
  ${PCL_LIBRARIES}
  ${Boost_LIBRARIES}
)

add_executable(post_scan_registration_replay apps/diagnostics/post_scan_registration_replay.cc)
target_link_libraries(post_scan_registration_replay ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
add_executable(post_scan_reference_change_replay apps/diagnostics/post_scan_reference_change_replay.cc)
target_link_libraries(post_scan_reference_change_replay ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})

include(CTest)
if(BUILD_TESTING)
  add_executable(localization_recovery_policy_test tests/localization_recovery_policy_test.cc)
  add_test(NAME localization_recovery_policy_test COMMAND localization_recovery_policy_test)
  foreach(imu_test fixed_scale_imu_initializer_test visual_metric_imu_reset_test map_gravity_test fixed_scale_imu_commit_test)
    add_executable(${imu_test} tests/${imu_test}.cc)
    target_link_libraries(${imu_test} ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
    add_test(NAME ${imu_test} COMMAND ${imu_test})
  endforeach()
  add_executable(trajectory_scale_correction_test tests/trajectory_scale_correction_test.cc)
  target_link_libraries(trajectory_scale_correction_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME trajectory_scale_correction_test COMMAND trajectory_scale_correction_test)
  add_executable(inertial_scale_jacobian_test tests/inertial_scale_jacobian_test.cc)
  target_link_libraries(inertial_scale_jacobian_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME inertial_scale_jacobian_test COMMAND inertial_scale_jacobian_test)
  add_executable(inertial_initialization_transaction_test tests/inertial_initialization_transaction_test.cc)
  target_link_libraries(inertial_initialization_transaction_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME inertial_initialization_transaction_test COMMAND inertial_initialization_transaction_test)
  add_executable(feature_map_belief_adapter_test tests/feature_map_belief_adapter_test.cc)
  target_link_libraries(feature_map_belief_adapter_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME feature_map_belief_adapter_test COMMAND feature_map_belief_adapter_test)
  add_executable(legacy_mono_map_update_test tests/legacy_mono_map_update_test.cc)
  target_link_libraries(legacy_mono_map_update_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME legacy_mono_map_update_test COMMAND legacy_mono_map_update_test)
  foreach(scan_test post_scan_local_map_snapshot_test post_scan_track_reconstruction_test post_scan_prior_rematcher_test post_scan_reference_change_audit_test post_scan_mono_geometry_refiner_test post_scan_frame_support_test post_scan_alignment_uncertainty_test post_scan_trusted_validation_test post_scan_appearance_update_test)
    add_executable(${scan_test} tests/${scan_test}.cc)
    target_link_libraries(${scan_test} ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
    add_test(NAME ${scan_test} COMMAND ${scan_test})
  endforeach()
  add_test(NAME post_scan_reference_change_replay_test
    COMMAND post_scan_reference_change_audit_test $<TARGET_FILE:post_scan_reference_change_replay>)
  add_executable(post_scan_map_alignment_adapter_test
    tests/post_scan_map_alignment_adapter_test.cc
  )
  target_link_libraries(post_scan_map_alignment_adapter_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME post_scan_map_alignment_adapter_test
    COMMAND post_scan_map_alignment_adapter_test)
  add_executable(rgbd_pipeline_test
    tests/rgbd_pipeline_test.cc
  )
  target_link_libraries(rgbd_pipeline_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME rgbd_pipeline_test COMMAND rgbd_pipeline_test)

  add_executable(visual_localization_test
    tests/visual_localization_test.cc
  )
  target_link_libraries(visual_localization_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME visual_localization_test COMMAND visual_localization_test)

  add_executable(visual_temporal_map_tracker_test
    tests/visual_temporal_map_tracker_test.cc
  )
  target_link_libraries(visual_temporal_map_tracker_test
    ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES}
  )
  add_test(NAME visual_temporal_map_tracker_test COMMAND visual_temporal_map_tracker_test)

  add_executable(retroactive_submap_test
    tests/retroactive_submap_test.cc
  )
  target_link_libraries(retroactive_submap_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME retroactive_submap_test COMMAND retroactive_submap_test)

  add_executable(visual_keyframe_index_test
    tests/visual_keyframe_index_test.cc
  )
  target_link_libraries(visual_keyframe_index_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME visual_keyframe_index_test COMMAND visual_keyframe_index_test)

  add_executable(ground_truth_map_builder_test
    tests/ground_truth_map_builder_test.cc
  )
  target_link_libraries(ground_truth_map_builder_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME ground_truth_map_builder_test COMMAND ground_truth_map_builder_test)

  add_executable(world_similarity_test
    tests/world_similarity_test.cc
  )
  target_link_libraries(world_similarity_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME world_similarity_test COMMAND world_similarity_test)

  add_executable(inertial_prior_marginalization_test
    tests/inertial_prior_marginalization_test.cc
  )
  target_link_libraries(inertial_prior_marginalization_test
    ${PROJECT_NAME}
  )
  add_test(NAME inertial_prior_marginalization_test
    COMMAND inertial_prior_marginalization_test)

  add_executable(map_vio_backend_test
    tests/map_vio_backend_test.cc
  )
  target_link_libraries(map_vio_backend_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME map_vio_backend_test COMMAND map_vio_backend_test)
  add_executable(map_vio_runtime_test tests/map_vio_runtime_test.cc)
  target_link_libraries(map_vio_runtime_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME map_vio_runtime_test COMMAND map_vio_runtime_test)

  add_executable(map_reprojection_backend_test tests/map_reprojection_backend_test.cc)
  target_link_libraries(map_reprojection_backend_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME map_reprojection_backend_test COMMAND map_reprojection_backend_test)
  add_executable(map_reprojection_native_ba_test tests/map_reprojection_native_ba_test.cc)
  target_link_libraries(map_reprojection_native_ba_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME map_reprojection_native_ba_test COMMAND map_reprojection_native_ba_test)
  add_executable(native_map_relation_test tests/native_map_relation_test.cc)
  target_link_libraries(native_map_relation_test ${PROJECT_NAME} ${PCL_LIBRARIES} ${Boost_LIBRARIES})
  add_test(NAME native_map_relation_test COMMAND native_map_relation_test)

  add_executable(map_vio_track_prior_test
    tests/map_vio_track_prior_test.cc
  )
  target_compile_options(map_vio_track_prior_test PRIVATE -O0 -g0)
  target_link_libraries(map_vio_track_prior_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME map_vio_track_prior_test COMMAND map_vio_track_prior_test)

  add_executable(map_vio_cost_recovery_test
    tests/map_vio_cost_recovery_test.cc
  )
  target_link_libraries(map_vio_cost_recovery_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME map_vio_cost_recovery_test COMMAND map_vio_cost_recovery_test)

  add_executable(slam_coordinate_reset_test
    tests/slam_coordinate_reset_test.cc
  )
  add_test(NAME slam_coordinate_reset_test COMMAND slam_coordinate_reset_test)

  add_executable(merge_inertial_ba_smoke_test
    tests/merge_inertial_ba_smoke_test.cc
  )
  target_link_libraries(merge_inertial_ba_smoke_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME merge_inertial_ba_smoke_test
    COMMAND merge_inertial_ba_smoke_test)

  add_executable(preimu_scale_gauge_test
    tests/preimu_scale_gauge_test.cc
  )
  target_link_libraries(preimu_scale_gauge_test
    ${PROJECT_NAME}
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
  )
  add_test(NAME preimu_scale_gauge_test COMMAND preimu_scale_gauge_test)
endif()
