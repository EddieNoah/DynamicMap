#include "FrameInput.h"
#include "FeatureMapBeliefAdapter.h"
#include "LegacyMonoMapUpdate.h"
#include "PostScanMapAlignmentAdapter.h"
#include "PostScanLocalMapSnapshot.h"
#include "PostScanTrackReconstruction.h"
#include "PostScanPriorRematcher.h"
#include "PostScanMonoGeometryRefiner.h"
#include "PostScanFrameSupport.h"
#include "PostScanAlignmentUncertainty.h"
#include "PostScanTrustedValidation.h"
#include "PostScanAppearanceUpdate.h"
#include "PostScanReferenceChangeAudit.h"
#include "FixedScaleImuInitializer.h"
#include "GlobalAnchorEstimator.h"
#include "GroundTruthMapBuilder.h"
#include "ExplorationSubmap.h"
#include "RetroactiveSubmap.h"
#include "ImuInput.h"
#include "KeyFrame.h"
#include "LocalSlamTrajectoryFinalization.h"
#include "Map.h"
#include "MapPoint.h"
#include "PoseWindowOptimizer.h"
#include "MapVioBackend.h"
#include "SessionSubmap.h"
#include "SlamCoordinateReset.h"
#include "LocalizationRecoveryPolicy.h"
#include "SparseRgbVoxelEvidence.h"
#include "System.h"
#include "VideoProcessor.h"
#include "VisualFeatureMap.h"
#include "VisualKeyframeIndex.h"
#include "VisualLocalizer.h"
#include "VisualTemporalMapTracker.h"
#include "third_party/DBoW2/DUtils/Random.h"

#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <opencv2/core/persistence.hpp>
#include <opencv2/imgproc.hpp>

#include <boost/filesystem.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = boost::filesystem;
using ORB_SLAM3::FrameInput;
using ORB_SLAM3::ImuInput;
using ORB_SLAM3::InputFrame;

namespace {

// Combine the right-tangent uncertainty of two independent prior-map pose
// solves into the relative camera-motion factor consumed by Tracker.  The
// factor is deliberately expressed in the local SLAM frame; this routine
// only transports uncertainty and never estimates a map-to-local transform.
bool BuildRelativeConstraintInformation(
    const Eigen::Matrix<double, 6, 6>& previousCovariance,
    const Eigen::Matrix<double, 6, 6>& previousInformation,
    const ORB_SLAM3::VisualLocalizationResult& current,
    Eigen::Matrix<double, 6, 6>* information)
{
    if(!information) return false;
    const auto finitePositiveCovariance = [](const Eigen::Matrix<double,6,6>& value) {
        if(!value.allFinite()) return false;
        const Eigen::Matrix<double,6,6> symmetric =
            0.5 * (value + value.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> solver(
            symmetric);
        return solver.info() == Eigen::Success &&
               solver.eigenvalues().allFinite() &&
               solver.eigenvalues().minCoeff() > 1e-12;
    };
    const auto inverseInformation = [&](const Eigen::Matrix<double,6,6>& value,
                                        Eigen::Matrix<double,6,6>* result) {
        if(!result || !value.allFinite()) return false;
        const Eigen::Matrix<double,6,6> symmetric =
            0.5 * (value + value.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> solver(
            symmetric);
        if(solver.info() != Eigen::Success ||
           !solver.eigenvalues().allFinite() ||
           solver.eigenvalues().minCoeff() <= 1e-12)
            return false;
        *result = solver.eigenvectors() *
            solver.eigenvalues().cwiseInverse().asDiagonal() *
            solver.eigenvectors().transpose();
        return result->allFinite();
    };

    Eigen::Matrix<double, 6, 6> covariance;
    if(finitePositiveCovariance(previousCovariance))
        covariance = 0.5 * (previousCovariance + previousCovariance.transpose());
    else if(!inverseInformation(previousInformation, &covariance))
        covariance = Eigen::Matrix<double,6,6>::Identity();

    Eigen::Matrix<double, 6, 6> currentCovariance;
    if(current.pose_information_valid &&
       finitePositiveCovariance(current.pose_covariance)) {
        currentCovariance = 0.5 *
            (current.pose_covariance + current.pose_covariance.transpose());
    } else if(current.pose_information_valid &&
              inverseInformation(current.pose_information, &currentCovariance)) {
        // The localizer may provide only information for older map entries.
    } else {
        currentCovariance = Eigen::Matrix<double,6,6>::Identity();
    }

    covariance += currentCovariance;
    if(!covariance.allFinite() || covariance.norm() <= 1e-12)
        covariance = Eigen::Matrix<double,6,6>::Identity();

    // For Z = T_previous_map * T_current_map^{-1}, endpoint right-tangent
    // errors are transported by Ad(T_current_map).  A plain covariance sum is
    // only valid at the origin and gives incorrect translation uncertainty as
    // soon as the map frame has a non-zero camera pose.
    const Eigen::Matrix3d rotation =
        current.T_camera_map.rotationMatrix().cast<double>();
    const Eigen::Vector3d translation =
        current.T_camera_map.translation().cast<double>();
    Eigen::Matrix<double, 6, 6> adjoint =
        Eigen::Matrix<double, 6, 6>::Zero();
    adjoint.topLeftCorner<3,3>() = rotation;
    adjoint.bottomRightCorner<3,3>() = rotation;
    adjoint.bottomLeftCorner<3,3>() =
        Sophus::SO3d::hat(translation) * rotation;
    covariance = adjoint * covariance * adjoint.transpose();

    covariance.topLeftCorner<3,3>().diagonal().array() +=
        0.01745329252 * 0.01745329252;
    covariance.bottomRightCorner<3,3>().diagonal().array() += 0.05 * 0.05;
    covariance = 0.5 * (covariance + covariance.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eig(covariance);
    if(eig.info() != Eigen::Success) return false;
    if(!eig.eigenvalues().allFinite()) return false;
    const Eigen::VectorXd values = eig.eigenvalues().cwiseMax(1e-9);
    covariance = eig.eigenvectors() * values.asDiagonal() *
                 eig.eigenvectors().transpose();
    return inverseInformation(covariance, information);
}

struct RuntimeSettings {
    ORB_SLAM3::VisualCameraModel camera;
    bool pinhole_camera = true;
    int orb_features = 2000;
    float orb_scale_factor = 1.2f;
    int orb_levels = 8;
    int orb_initial_fast_threshold = 20;
    int orb_minimum_fast_threshold = 7;
    bool rgb = false;
    float depth_map_factor = 1.0f;
    double fps = 30.0;
    int original_width = 0;
    int original_height = 0;
};

struct LocalizationAbMapSpec {
    std::string label;
    std::string feature_map_path;
};

struct CommandOptions {
    enum class GroundTruthKeyType {
        AUTO,
        FRAME,
        TIMESTAMP
    };

    std::string depth;
    std::string timestamps;
    std::string imu;
    std::string gt_poses;
    bool gt_poses_provided = false;
    GroundTruthKeyType gt_key_type = GroundTruthKeyType::AUTO;
    std::string gt_report;
    std::string gt_map_report;
    int gt_map_minimum_observations = 3;
    float gt_map_minimum_parallax_deg = 1.5f;
    float gt_map_maximum_reprojection_rmse_px = 2.0f;
    float gt_map_maximum_reprojection_error_px = 4.0f;
    float gt_map_minimum_depth_m = 0.1f;
    float gt_map_maximum_depth_m = 80.0f;
    float gt_map_maximum_time_error_s = 0.02f;
    std::string slam_trajectory_output;
    std::string closed_gap_trajectory_output;
    // Backfilled states from the same continuous Map-VIO segment. This is a
    // trajectory-only sidecar; it never changes per-frame map-update gates.
    std::string map_vio_history_output;
    // Optional value-only sidecar retaining the whole explored local session.
    // It is independent from the persistent .vmap update.
    std::string exploration_submap_output;
    // Optional audit of observations rebuilt from the finalized backend
    // trajectory and MapPoint geometry.  This is deliberately opt-in: the
    // ordinary delayed SessionSubmap replay remains the update source unless
    // finalized_observation_update is explicitly requested.
    std::string finalized_observations_output;
    bool finalized_observation_update = false;
    // Complete ORB-SLAM Atlas artifacts.  These are separate from the
    // lightweight .vmap/.kidx pair used by VisualLocalizer.
    std::string atlas_output;
    std::string atlas_load;
    std::size_t max_features = 100000;
    int minimum_observations = 1;
    bool landmark_geometry_gate = true;
    float landmark_minimum_parallax_deg = 1.0f;
    std::size_t landmark_minimum_distance_group_samples = 8;
    float landmark_distance_log_mad_multiplier = 4.0f;
    float landmark_minimum_distance_outlier_ratio = 10.0f;
    std::string landmark_geometry_ab_output;
    std::string landmark_geometry_diagnostics;
    std::string landmark_geometry_strict_output;
    std::string landmark_geometry_strict_diagnostics;
    float landmark_strict_distance_log_mad_multiplier = 2.0f;
    float landmark_strict_minimum_distance_outlier_ratio = 8.0f;
    int minimum_inliers = 20;
    int failures_to_fallback = 3;
    int successes_to_recover = 3;
    bool depth_gate = true;
    std::string update_output;
    int minimum_update_confirmations = 3;
    int minimum_update_frame_gap = 3;
    float maximum_update_spread_m = 0.12f;
    int maximum_update_descriptor_distance = 55;
    // Data queries learn the next map generation by default.  This is an
    // explicit diagnostic escape hatch for runs that must not produce a map.
    bool disable_map_update = false;
    std::size_t maximum_pending_update_clusters = 20000;
    std::size_t maximum_update_observations = 500000;
    int lifecycle_failures_to_uncertain = 3;
    int lifecycle_failures_to_obsolete = 8;
    int lifecycle_successes_to_reactivate = 2;
    int lifecycle_minimum_failure_frame_gap = 3;
    bool lifecycle_nearby_keypoint_gate = true;
    float lifecycle_keypoint_radius_px = 12.0f;
    int lifecycle_max_descriptor_distance = 55;
    float lifecycle_occlusion_tolerance_m = 0.15f;
    bool lifecycle_updates = true;
    bool lifecycle_viewpoint_gate = false;
    float lifecycle_max_viewpoint_angle_deg = 60.0f;
    std::string lifecycle_viewpoint_ab_output;

    // Passive prior-map localization arms. They consume the same prepared
    // image frames as the control map and share the one continuously running
    // SLAM/VIO process, but never influence navigation, anchoring, or updates.
    std::vector<LocalizationAbMapSpec> localization_ab_maps;
    std::string localization_ab_report;
    std::string pnp_match_report;
    // Opt into the tracker-refined pose after an accepted global prior.
    // Keep the established output until the experimental path is evaluated.
    bool publish_optimized_pose = false;
    // Keep the bounded absolute/relative pose window opt-in.  Direct PnP is
    // the default until a longer replay shows a repeatable gain.
    int pnp_window_size = 0;
    float pnp_window_max_translation_residual_m = 0.15f;
    float pnp_window_max_rotation_residual_deg = 3.0f;
    // Optional per-frame PnP-to-SLAM prediction bounds. Negative disables
    // the override and preserves the tracker's existing consistency limits.
    float pnp_slam_max_translation_delta_m = -1.0f;
    float pnp_slam_max_rotation_delta_deg = -1.0f;

    // Optional active cascade: keep the positional feature map as the
    // reference, and try this append-only descendant only when the reference
    // localization is rejected. This remains an experimental query-only
    // policy until lifecycle/update ownership has been validated separately.
    bool reference_first_localization = false;
    LocalizationAbMapSpec localization_fallback_map;
    // Optional write-back target for the reference-first cascade.  When set,
    // fallback observations are appended to the already loaded descendant
    // map; the reference map remains read-only for this update path.
    std::string reference_first_update_output;

    // Multi-frame local-to-reference bridge parameters.  Keeping these on
    // the executable makes the policy reproducible in dataset sweeps while
    // leaving the estimator usable by other clients through its library API.
    std::size_t anchor_window_size = 8;
    int anchor_minimum_anchors = 3;
    int anchor_stable_updates = 2;
    float anchor_max_translation_jump_m = 1.5f;
    float anchor_max_rotation_jump_deg = 25.0f;
    float anchor_max_translation_residual_m = 0.20f;
    float anchor_max_rotation_residual_deg = 5.0f;
    std::size_t anchor_scale_window_size = 30;
    std::size_t anchor_scale_minimum_pairs = 6;
    float anchor_scale_minimum_baseline_m = 0.50f;
    float anchor_minimum_scale = 0.75f;
    float anchor_maximum_scale = 1.30f;
    float anchor_maximum_scale_mad = 0.05f;
    float anchor_maximum_similarity_rmse_m = 0.10f;
    int anchor_reanchor_after_rejections = 4;
    int anchor_max_gap_frames = 45;
    int anchor_max_propagation_gap_frames = 90;
    // A local SLAM pose can be revised without changing the Atlas map ID
    // (for example after visual recovery).  These per-frame bounds protect an
    // already established local-to-map transform from that discontinuity.
    float slam_max_frame_translation_jump_m = 0.50f;
    float slam_max_frame_rotation_jump_deg = 15.0f;
    int session_max_segment_frames = 120;
    float session_max_bridge_drift_m = 0.25f;
    float session_max_bridge_drift_deg = 5.0f;
    // The posterior session-submap correction is part of the normal query
    // path.  Keep both stages enabled by default; the explicit --no-* options
    // below remain available for controlled legacy/A-B runs.
    bool session_local_anchor_refinement = true;
    bool session_local_anchor_pose_graph = true;
    bool session_local_anchor_ab = false;
    std::string session_local_anchor_ab_output;
    std::string session_track_diagnostics_prefix;
    bool session_continuous_observations = false;
    bool finalized_update_replay = false;
    bool finalized_similarity_bridge = false;
    // Run the finalized replay twice from the same final Atlas state: the
    // primary arm keeps the legacy SE(3) scale gate and the shadow arm uses
    // the global similarity fit. The two arms never share mutable state.
    std::string finalized_similarity_ab_output;
    int finalized_update_wait_ms = 5000;
    // Test-only barrier: after each Track* call, drain LocalMapping and wait
    // for LoopClosing to finish its current operation before reading the
    // snapshot or contributing observations to a map update.
    bool deterministic_step = false;
    int deterministic_step_timeout_ms = 5000;
    std::size_t session_min_local_anchor_updates = 2;
    int session_max_local_anchor_gap_frames = 45;
    float session_local_anchor_smoothness = 2.0f;
    float session_local_anchor_segment_prior = 2.0f;
    float session_local_anchor_huber_translation_m = 0.08f;
    float session_local_anchor_huber_rotation_deg = 1.0f;
    float session_max_local_anchor_correction_m = 0.25f;
    float session_max_local_anchor_correction_deg = 3.0f;

    // Positive-only sparse RGB evidence audit for delayed fallback submaps.
    bool sparse_voxel_audit = true;
    // Explicit experiment profile.  It is also enabled by
    // ROOM_MAPPING_RELAXED_UPDATE_PROFILE=1 for scripted replays.
    bool relaxed_update_profile = false;
    float sparse_voxel_size_m = 0.20f;
    int sparse_voxel_min_track_frames = 3;
    float sparse_voxel_max_track_rmse_m = 0.08f;
    int sparse_voxel_max_descriptor_distance = 55;
    float sparse_voxel_max_uncertainty_m = 0.25f;
    float sparse_voxel_min_baseline_m = 0.05f;
    float sparse_voxel_min_view_angle_deg = 0.5f;
    int sparse_voxel_overlap_radius = 1;
    float sparse_voxel_max_reference_distance_m = 0.30f;
    std::size_t sparse_voxel_min_overlap_voxels = 3;
    float sparse_voxel_min_overlap_ratio = 0.05f;
    std::string sparse_voxel_segment_ab_output;
    int sparse_voxel_segment_max_anchor_age_frames = 15;
    std::size_t sparse_voxel_segment_min_overlap_voxels = 3;
    float sparse_voxel_segment_min_overlap_ratio = 0.50f;

    // Global retrieval proposal before local ORB/PnP verification.
    bool projection_tracking = true;
    float projection_search_radius_px = 20.0f;
    int projection_recovery_max_frames = 5;
    float projection_recovery_radius_growth = 1.5f;
    float projection_recovery_max_radius_px = 60.0f;
    bool global_retrieval = true;
    int retrieval_top_k = 4;
    int retrieval_max_candidates = 4096;
    int retrieval_min_candidates = 64;
    int retrieval_max_hamming = 96;
    bool keyframe_index = true;
    std::string keyframe_index_path;
    std::size_t keyframe_max_keyframes = 2000;
    std::size_t keyframe_max_descriptors = 512;
    int keyframe_min_descriptors = 8;
    int keyframe_top_k = 8;
    bool keyframe_route_supplement = false;
    bool keyframe_coarse_index = true;
    int keyframe_coarse_search_neighbours = 32;
    int keyframe_coarse_max_query_descriptors = 400;
    int keyframe_coarse_max_candidates = 1400;
};

struct GroundTruthPose {
    double key = 0.0;
    int frame_index = -1;
    // Scalar storage avoids fixed-size Eigen alignment requirements while
    // retaining the precision of the source trajectory for fixed-pose
    // triangulation.
    double camera_x = 0.0;
    double camera_y = 0.0;
    double camera_z = 0.0;
    double quaternion_x = 0.0;
    double quaternion_y = 0.0;
    double quaternion_z = 0.0;
    double quaternion_w = 1.0;
};

struct GroundTruthKeyframeMatch {
    ORB_SLAM3::KeyFrame* keyframe = nullptr;
    const GroundTruthPose* pose = nullptr;
    int source_frame = -1;
    double time_error_s = std::numeric_limits<double>::infinity();
};

struct GroundTruthKeyframeMatchReport {
    std::size_t total_keyframes = 0;
    std::size_t matched_keyframes = 0;
    std::size_t rejected_invalid_timestamp = 0;
    std::size_t rejected_timestamp_mismatch = 0;
    std::size_t rejected_missing_pose = 0;
    double maximum_time_error_s = 0.0;
};

struct GroundTruthObservationCollectionReport {
    std::size_t input_map_points = 0;
    std::size_t bad_map_points = 0;
    std::size_t input_observations = 0;
    std::size_t accepted_observations = 0;
    std::size_t rejected_bad_keyframe = 0;
    std::size_t rejected_missing_ground_truth = 0;
    std::size_t rejected_invalid_keypoint = 0;
};

struct GroundTruthObservationSource {
    ORB_SLAM3::KeyFrame* keyframe = nullptr;
    int keypoint_index = -1;
};

struct GroundTruthLandmarkSource {
    ORB_SLAM3::Map* map = nullptr;
    ORB_SLAM3::MapPoint* map_point = nullptr;
    uint64_t map_id = 0;
    uint64_t map_point_id = 0;
    std::vector<GroundTruthObservationSource> observations;
};

struct GroundTruthExportCandidate {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    std::size_t input_index = 0;
    uint64_t map_id = 0;
    uint64_t map_point_id = 0;
    uint32_t observations = 0;
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    cv::Mat descriptor;
};

enum class GroundTruthArtifactRole {
    FEATURE_MAP,
    KEYFRAME_INDEX,
    BELIEF_REPOSITORY,
    REPORT
};

struct GroundTruthArtifact {
    std::string target;
    std::string staged;
    std::string backup;
    GroundTruthArtifactRole role = GroundTruthArtifactRole::REPORT;
    bool had_old = false;
    bool installed = false;
};

bool IsMapSidecar(GroundTruthArtifactRole role) {
    return role == GroundTruthArtifactRole::KEYFRAME_INDEX ||
           role == GroundTruthArtifactRole::BELIEF_REPOSITORY;
}

void RemoveStagedArtifact(const GroundTruthArtifact& artifact,
                          const std::string& path,
                          boost::system::error_code& error) {
    if (artifact.role == GroundTruthArtifactRole::BELIEF_REPOSITORY) {
        fs::remove_all(path, error);
    } else {
        fs::remove(path, error);
    }
}

struct SimilarityCalibration {
    bool valid = false;
    std::size_t matched_keyframes = 0;
    std::size_t total_keyframes = 0;
    std::size_t inlier_keyframes = 0;
    float inlier_threshold_m = 0.15f;
    float inlier_rmse_m = std::numeric_limits<float>::infinity();
    float inlier_p95_m = std::numeric_limits<float>::infinity();
    float scale = 1.0f;
    Eigen::Matrix3f rotation = Eigen::Matrix3f::Identity();
    Eigen::Vector3f translation = Eigen::Vector3f::Zero();
    float center_rmse_m = std::numeric_limits<float>::infinity();
    float center_p95_m = std::numeric_limits<float>::infinity();
};

bool FileExists(const std::string& path) {
    std::ifstream stream(path.c_str());
    return stream.good();
}

std::string AtlasArtifactPath(const std::string& path) {
    if (path.empty()) return path;
    if (path.size() >= 4 &&
        path.substr(path.size() - 4) == ".osa") {
        return path;
    }
    return path + ".osa";
}

void WritePose(std::ostream& stream, const Sophus::SE3f& cameraFromMap,
               bool valid);

bool WriteFinalizedSlamTrajectory(const std::string& path,
                                  ORB_SLAM3::System& slam,
                                  std::string* error,
                                  int frameIndexOffset = 0) {
    if (path.empty()) {
        if (error) error->clear();
        return true;
    }

    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open SLAM trajectory output: " + path;
        return false;
    }

    const ORB_SLAM3::FinalizedFramePoseVector poses =
        slam.GetFinalizedFramePoses();
    // Keep the input-order frame identity in the finalized export.  The
    // resolved trajectory is reconstructed after backend shutdown, so this
    // row index is the only stable way for downstream local-trajectory
    // evaluation to distinguish a lost frame from a shortened stream.
    stream << "frame_index,timestamp,map_id,lost,pose_valid,tx,ty,tz,qx,qy,qz,qw\n";
    stream << std::setprecision(12);
    std::size_t validPoses = 0;
    for (std::size_t frameIndex = 0; frameIndex < poses.size(); ++frameIndex) {
        const ORB_SLAM3::FinalizedFramePose& pose = poses[frameIndex];
        const bool valid = !pose.lost &&
            pose.camera_from_world.matrix().allFinite();
        stream << (static_cast<long long>(frameIndexOffset) +
                   static_cast<long long>(frameIndex)) << ","
               << pose.timestamp << ","
               << pose.map_id << ","
               << (pose.lost ? 1 : 0) << "," << (valid ? 1 : 0);
        if (!valid) {
            stream << ",nan,nan,nan,nan,nan,nan,nan\n";
            continue;
        }

        const Sophus::SE3f worldFromCamera =
            pose.camera_from_world.inverse();
        Eigen::Quaternionf quaternion(worldFromCamera.rotationMatrix());
        quaternion.normalize();
        const Eigen::Vector3f translation = worldFromCamera.translation();
        stream << "," << translation.x() << "," << translation.y() << ","
               << translation.z() << "," << quaternion.x() << ","
               << quaternion.y() << "," << quaternion.z() << ","
               << quaternion.w() << "\n";
        ++validPoses;
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing SLAM trajectory: " + path;
        return false;
    }
    std::cout << "[visual-localization] finalized SLAM trajectory written: "
              << path << " valid=" << validPoses << "/" << poses.size()
              << std::endl;
    if (error) error->clear();
    return true;
}

using ORB_SLAM3::LocalSlamTrajectoryRow;

using LocalSlamTrajectoryRows = std::vector<
    LocalSlamTrajectoryRow,
    Eigen::aligned_allocator<LocalSlamTrajectoryRow>>;

struct OnlineLocalVioSegment {
    uint64_t map_id = std::numeric_limits<uint64_t>::max();
    uint64_t coordinate_revision = 0;
    ORB_SLAM3::MapVioBackend::Result result;
};
using OnlineLocalVioSegments = std::vector<OnlineLocalVioSegment>;

const ORB_SLAM3::FinalizedFramePose* FindFinalizedFramePose(
    const ORB_SLAM3::FinalizedFramePoseVector& poses, double timestamp);

const char* TrackingStateNameForExport(int state) {
    switch (state) {
        case 1: return "NOT_INITIALIZED";
        case 2: return "OK";
        case 3: return "RECENTLY_LOST";
        case 4: return "LOST";
        case 5: return "OK_KLT";
        default: return "NO_POSE";
    }
}

LocalSlamTrajectoryRows ResolveIndependentLocalSlamRows(
    const LocalSlamTrajectoryRows& rows,
    ORB_SLAM3::System& slam,
    const OnlineLocalVioSegments& onlineSegments,
    std::set<double>* windowRefinedTimes = nullptr) {
    // SLAM's own backend can rotate/rescale its local world during inertial
    // initialization and BA. Reconstruct historical frame poses using the
    // latest reference keyframes after shutdown, while preserving every
    // online reliability marker. This is only finalization inside the local
    // Atlas; it does not read any prior-map alignment or transform.
    ORB_SLAM3::FinalizedFramePoseVector finalizedPoses =
        slam.GetFinalizedFramePoses(true);
    std::sort(finalizedPoses.begin(), finalizedPoses.end(),
              [](const ORB_SLAM3::FinalizedFramePose& left,
                 const ORB_SLAM3::FinalizedFramePose& right) {
                  return left.timestamp < right.timestamp;
              });

    // Accepted window corrections are already bound to the surviving native
    // keyframe history. A finalized native pose includes later joint BA/loop
    // corrections and is authoritative. Archived window estimates are only
    // a same-generation fallback when no finalized reference is available.
    struct WindowPose {
        uint64_t map_id;
        uint64_t revision;
        Sophus::SE3f camera_from_local;
    };
    std::map<double, WindowPose> windowPoses;
    for (const OnlineLocalVioSegment& segment : onlineSegments) {
        if (!segment.result.tracker_state_applied) continue;
        const auto& history = segment.result.history_states;
        const auto& poses = segment.result.history_camera_from_odom;
        for (std::size_t index = 0; index < std::min(history.size(), poses.size());
             ++index) {
            if (std::isfinite(history[index].timestamp) &&
                poses[index].matrix().allFinite()) {
                windowPoses[history[index].timestamp] = WindowPose{
                    segment.map_id, segment.coordinate_revision,
                    poses[index].cast<float>()};
            }
        }
    }

    LocalSlamTrajectoryRows resolved;
    resolved.reserve(rows.size());
    if (windowRefinedTimes) windowRefinedTimes->clear();
    for (const LocalSlamTrajectoryRow& captured : rows) {
        LocalSlamTrajectoryRow row = ORB_SLAM3::FinalizeLocalSlamTrajectoryRow(
            captured, FindFinalizedFramePose(finalizedPoses, captured.timestamp));
        const auto windowPose = windowPoses.find(captured.timestamp);
        if (!row.pose_is_finalized && captured.pose_valid && !captured.pose_is_unverified_hold &&
            windowPose != windowPoses.end() &&
            windowPose->second.map_id == captured.map_id &&
            windowPose->second.revision == captured.coordinate_revision &&
            row.coordinate_revision == captured.coordinate_revision) {
            row.camera_from_local = windowPose->second.camera_from_local;
            if (windowRefinedTimes) windowRefinedTimes->insert(row.timestamp);
        }
        resolved.push_back(std::move(row));
    }
    return resolved;
}

bool WriteIndependentLocalSlamTrajectory(
    const std::string& path,
    const LocalSlamTrajectoryRows& rows,
    ORB_SLAM3::System& slam,
    const OnlineLocalVioSegments& onlineSegments,
    std::string* error) {
    if (path.empty()) {
        if (error) error->clear();
        return true;
    }

    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open local SLAM trajectory output: " + path;
        return false;
    }

    std::set<double> windowRefinedTimes;
    const LocalSlamTrajectoryRows resolvedRows = ResolveIndependentLocalSlamRows(
        rows, slam, onlineSegments, &windowRefinedTimes);

    stream << "frame_index,timestamp,tracking_state,tracking_state_name,lost,"
              "map_id,coordinate_revision,capture_coordinate_revision,"
              "visual_recovery_epoch,pose_valid,"
              "pose_is_unverified_hold,pose_source,tx,ty,tz,qx,qy,qz,qw,"
              "reference_keyframe_id,resolved_reference_keyframe_id,"
              "reference_parent_hops,frame_reference_translation_m\n";
    stream << std::setprecision(12);
    std::size_t validPoses = 0;
    std::size_t heldPoses = 0;
    std::size_t finalizedPoseCount = 0;
    std::size_t windowPoseCount = 0;
    for (const LocalSlamTrajectoryRow& row : resolvedRows) {
        const bool windowRefined = windowRefinedTimes.count(row.timestamp) != 0;
        if (windowRefined) ++windowPoseCount;
        bool poseValid = row.pose_valid &&
            row.camera_from_local.matrix().allFinite();

        const bool lost = row.tracking_state == 3 || row.tracking_state == 4;
        stream << row.frame_index << "," << row.timestamp << ","
               << row.tracking_state << ","
               << TrackingStateNameForExport(row.tracking_state) << ","
               << (lost ? 1 : 0) << "," << row.map_id << ","
               << row.coordinate_revision << ","
               << row.capture_coordinate_revision << ","
               << row.visual_recovery_epoch << ","
               << (poseValid ? 1 : 0) << ","
               << (poseValid && row.pose_is_unverified_hold ? 1 : 0) << ","
               << (row.pose_is_unverified_hold ? "tracker_hold"
                    : (windowRefined ? "tracker_window_optimized"
                    : (row.pose_is_finalized ? "tracker_local_finalized"
                                             : "tracker_local_captured")));
        WritePose(stream, row.camera_from_local, poseValid);
        stream << "," << row.reference_keyframe_id << ","
               << row.resolved_reference_keyframe_id << ","
               << row.reference_parent_hops << ","
               << row.frame_reference_translation_m << "\n";
        if (poseValid) {
            ++validPoses;
            if (row.pose_is_finalized) ++finalizedPoseCount;
            if (lost) ++heldPoses;
        }
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing local SLAM trajectory: " + path;
        return false;
    }
    std::cout << "[visual-localization] independent local SLAM trajectory written: "
              << path << " valid=" << validPoses << "/" << rows.size()
              << " finalized_local=" << finalizedPoseCount
              << " window_optimized=" << windowPoseCount
              << " lost_or_recently_lost_valid=" << heldPoses << std::endl;
    if (error) error->clear();
    return true;
}

std::string DefaultKeyframeIndexPath(const std::string& featureMapPath) {
    return featureMapPath + ".kidx";
}

std::string NormalizedAbsolutePath(const std::string& path) {
    // Preserve component order until existing symlinks have been resolved.
    // Normalizing `/alias/../file` first is incorrect when `alias` points to a
    // directory elsewhere: the kernel follows the link before applying `..`.
    const fs::path absolute = fs::absolute(fs::path(path));
    boost::system::error_code canonicalError;
    const fs::path canonical = fs::weakly_canonical(absolute, canonicalError);
    if (!canonicalError) return canonical.lexically_normal().generic_string();
    return absolute.lexically_normal().generic_string();
}

std::string NormalizedDirectoryEntryPath(const std::string& path) {
    const fs::path absolute = fs::absolute(fs::path(path));
    const fs::path parent = absolute.parent_path();
    if (parent.empty()) return absolute.lexically_normal().generic_string();
    return (fs::path(NormalizedAbsolutePath(parent.generic_string())) /
            absolute.filename()).lexically_normal().generic_string();
}

std::vector<std::string> NormalizedPathForms(const std::string& path) {
    std::vector<std::string> forms;
    if (path.empty()) return forms;
    forms.push_back(NormalizedAbsolutePath(path));
    const std::string entry = NormalizedDirectoryEntryPath(path);
    if (entry != forms.front()) forms.push_back(entry);
    return forms;
}

bool PathIsWithin(const fs::path& directory, const fs::path& candidate) {
    auto directoryPart = directory.begin();
    auto candidatePart = candidate.begin();
    while (directoryPart != directory.end() &&
           candidatePart != candidate.end() &&
           *directoryPart == *candidatePart) {
        ++directoryPart;
        ++candidatePart;
    }
    return directoryPart == directory.end();
}

std::string GroundTruthTemporaryPath(const std::string& path,
                                     const char* role) {
    static unsigned long long serial = 0;
    const long long now = static_cast<long long>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    return path + ".gt-" + role + "." + std::to_string(now) + "." +
        std::to_string(++serial);
}

bool CommitGroundTruthArtifacts(std::vector<GroundTruthArtifact>* artifacts,
                                std::string* error) {
    if (!artifacts || artifacts->empty()) {
        if (error) *error = "no ground-truth artifacts to commit";
        return false;
    }
    GroundTruthArtifact* featureMapArtifact = nullptr;
    for (GroundTruthArtifact& artifact : *artifacts) {
        if (artifact.target.empty()) {
            if (error) *error = "ground-truth artifact has an empty target";
            return false;
        }
        if (artifact.role == GroundTruthArtifactRole::FEATURE_MAP) {
            if (featureMapArtifact) {
                if (error) {
                    *error = "multiple ground-truth feature-map artifacts";
                }
                return false;
            }
            featureMapArtifact = &artifact;
        }
        artifact.backup = GroundTruthTemporaryPath(artifact.target, "backup");
        // Temporary names are unique; never delete an unexpected collision.
        if (fs::exists(artifact.backup)) {
            if (error) *error = "artifact backup already exists: " + artifact.backup;
            return false;
        }
    }
    if (!featureMapArtifact) {
        if (error) *error = "ground-truth feature-map artifact is missing";
        return false;
    }

    auto cleanupStaged = [&]() {
        for (const GroundTruthArtifact& artifact : *artifacts) {
            if (!artifact.staged.empty() && fs::exists(artifact.staged)) {
                boost::system::error_code removeError;
                RemoveStagedArtifact(artifact, artifact.staged, removeError);
            }
        }
    };
    auto rollback = [&]() -> std::string {
        std::string rollbackError;
        auto recordRollbackError = [&](const std::string& message) {
            if (rollbackError.empty()) rollbackError = message;
        };

        // Remove the incomplete new generation in reverse installation
        // order. If even that removal fails, stop immediately and retain all
        // old backups. Continuing could publish an old index next to a new
        // map that could not be removed.
        for (auto it = artifacts->rbegin(); it != artifacts->rend(); ++it) {
            GroundTruthArtifact& artifact = *it;
            if (artifact.installed && fs::exists(artifact.target)) {
                boost::system::error_code removeError;
                RemoveStagedArtifact(artifact, artifact.target, removeError);
                if (removeError) {
                    recordRollbackError(
                        "cannot remove partially committed output " +
                        artifact.target + "; previous outputs retained at "
                        "their backup paths: " + removeError.message());
                    cleanupStaged();
                    return rollbackError;
                }
            }
        }

        // Restore the map first. An old sidecar is restored only after the
        // old map is known to be published at its canonical path.
        bool oldMapPublished = false;
        if (featureMapArtifact->had_old &&
            fs::exists(featureMapArtifact->backup)) {
            boost::system::error_code restoreError;
            fs::rename(featureMapArtifact->backup,
                       featureMapArtifact->target, restoreError);
            if (restoreError) {
                recordRollbackError(
                    "cannot restore previous output " +
                    featureMapArtifact->target + "; backup retained at " +
                    featureMapArtifact->backup + ": " +
                    restoreError.message());
            } else {
                oldMapPublished = true;
            }
        } else if (!featureMapArtifact->had_old &&
                   fs::exists(featureMapArtifact->target)) {
            // moveExisting() may have failed before moving the old map.
            oldMapPublished = true;
        }

        for (GroundTruthArtifact& artifact : *artifacts) {
            if (&artifact == featureMapArtifact) continue;
            if (IsMapSidecar(artifact.role) &&
                !oldMapPublished) {
                if (artifact.had_old && fs::exists(artifact.backup)) {
                    recordRollbackError(
                        "previous map sidecar retained at " +
                        artifact.backup + " because the previous feature "
                        "map was not restored");
                }
                continue;
            }
            if (artifact.had_old && fs::exists(artifact.backup)) {
                boost::system::error_code restoreError;
                fs::rename(artifact.backup, artifact.target, restoreError);
                if (restoreError) {
                    recordRollbackError(
                        "cannot restore previous output " + artifact.target +
                        "; backup retained at " + artifact.backup + ": " +
                        restoreError.message());
                }
            }
        }
        cleanupStaged();
        // Successful rename removes the backup path. Any backup still present
        // is the only safe copy after a failed restore and must be retained.
        return rollbackError;
    };

    // Remove old outputs from their canonical names before installing any
    // new output. If the process is interrupted in this window, readers see
    // a missing artifact rather than a new map paired with an old sidecar.
    // Sidecars are removed before maps, so a crash cannot expose a new map
    // together with an old sidecar.
    auto moveExisting = [&](GroundTruthArtifact& artifact) -> bool {
        if (!fs::exists(artifact.target)) return true;
        boost::system::error_code moveError;
        fs::rename(artifact.target, artifact.backup, moveError);
        if (moveError) {
            const std::string rollbackError = rollback();
            if (error) {
                *error = "cannot stage existing ground-truth output " +
                    artifact.target + ": " + moveError.message();
                if (!rollbackError.empty()) {
                    *error += "; rollback also failed: " + rollbackError;
                }
            }
            return false;
        }
        artifact.had_old = true;
        return true;
    };
    for (GroundTruthArtifact& artifact : *artifacts) {
        if (IsMapSidecar(artifact.role) &&
            !moveExisting(artifact)) {
            return false;
        }
    }
    for (GroundTruthArtifact& artifact : *artifacts) {
        if (!IsMapSidecar(artifact.role) &&
            !moveExisting(artifact)) {
            return false;
        }
    }

    // The caller orders artifacts as map, sidecar, report. Keep that order
    // for installation so a crash can leave a map without an index, but
    // never a new index paired with an absent or old map.
    for (GroundTruthArtifact& artifact : *artifacts) {
        if (artifact.staged.empty()) continue;
        boost::system::error_code installError;
        fs::rename(artifact.staged, artifact.target, installError);
        if (installError) {
            const std::string rollbackError = rollback();
            if (error) {
                *error = "cannot commit ground-truth output " +
                    artifact.target + ": " + installError.message();
                if (!rollbackError.empty()) {
                    *error += "; rollback also failed: " + rollbackError;
                }
            }
            return false;
        }
        artifact.installed = true;
    }

    for (const GroundTruthArtifact& artifact : *artifacts) {
        if (fs::exists(artifact.backup)) {
            boost::system::error_code removeError;
            RemoveStagedArtifact(artifact, artifact.backup, removeError);
            if (removeError) {
                std::cerr << "[visual-localization] warning: cannot remove "
                             "ground-truth output backup "
                          << artifact.backup << ": "
                          << removeError.message() << std::endl;
            }
        }
    }
    if (error) error->clear();
    return true;
}

bool CheckDistinctOutputPaths(
    const std::vector<std::pair<std::string, std::string>>& outputs,
    std::string* error) {
    std::map<std::string, std::pair<std::size_t, std::string>> labelsByPath;
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        const auto& output = outputs[index];
        if (output.second.empty()) continue;
        const std::vector<std::string> normalizedOutput =
            NormalizedPathForms(output.second);
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (outputs[previous].second.empty()) continue;
            boost::system::error_code equivalentError;
            const bool equivalent = fs::equivalent(
                output.second, outputs[previous].second, equivalentError);
            if (equivalentError !=
                    boost::system::errc::no_such_file_or_directory &&
                equivalentError) {
                if (error) {
                    *error = "cannot compare " + output.first + " and " +
                        outputs[previous].first + " output targets: " +
                        equivalentError.message();
                }
                return false;
            }
            if (equivalent) {
                if (error) {
                    *error = output.first + " output overlaps " +
                        outputs[previous].first +
                        " output through the same filesystem object: " +
                        NormalizedDirectoryEntryPath(output.second);
                }
                return false;
            }
            const std::vector<std::string> normalizedPrevious =
                NormalizedPathForms(outputs[previous].second);
            for (const std::string& currentPath : normalizedOutput) {
                for (const std::string& previousPath : normalizedPrevious) {
                    const fs::path current(currentPath);
                    const fs::path prior(previousPath);
                    if (current == prior) continue;
                    if (!PathIsWithin(current, prior) &&
                        !PathIsWithin(prior, current)) {
                        continue;
                    }
                    if (error) {
                        *error = output.first + " output and " +
                            outputs[previous].first +
                            " output have an ancestor/descendant path: " +
                            current.generic_string() + " and " +
                            prior.generic_string();
                    }
                    return false;
                }
            }
        }
        for (const std::string& normalized : normalizedOutput) {
            const auto inserted = labelsByPath.emplace(
                normalized, std::make_pair(index, output.first));
            if (!inserted.second && inserted.first->second.first != index) {
                if (error) {
                    *error = output.first + " output overlaps " +
                        inserted.first->second.second + " output: " +
                        normalized;
                }
                return false;
            }
        }
    }
    if (error) error->clear();
    return true;
}

bool CheckOutputTargetsAreNotDirectories(
    const std::vector<std::pair<std::string, std::string>>& outputs,
    std::string* error) {
    for (const auto& output : outputs) {
        if (output.second.empty()) continue;
        boost::system::error_code statusError;
        const fs::file_status entryStatus = fs::symlink_status(
            output.second, statusError);
        if (statusError == boost::system::errc::no_such_file_or_directory) {
            statusError.clear();
            continue;
        }
        if (statusError) {
            if (error) {
                *error = "cannot inspect " + output.first + " output target " +
                    output.second + ": " + statusError.message();
            }
            return false;
        }
        if (!fs::exists(entryStatus)) continue;
        if (fs::is_directory(entryStatus)) {
            if (error) {
                *error = output.first + " output target is a directory: " +
                    NormalizedDirectoryEntryPath(output.second);
            }
            return false;
        }
        if (fs::is_symlink(entryStatus)) {
            if (error) {
                *error = output.first +
                    " output target must not be a symbolic link: " +
                    NormalizedDirectoryEntryPath(output.second);
            }
            return false;
        }
    }
    if (error) error->clear();
    return true;
}

bool CheckOutputInputPathCollisions(
    const std::vector<std::pair<std::string, std::string>>& outputs,
    const std::vector<std::pair<std::string, std::string>>& inputs,
    std::string* error) {
    std::map<std::string, std::string> inputLabelsByPath;
    for (const auto& input : inputs) {
        if (input.second.empty()) continue;
        for (const std::string& normalized :
             NormalizedPathForms(input.second)) {
            inputLabelsByPath.emplace(normalized, input.first);
        }
    }
    for (const auto& output : outputs) {
        if (output.second.empty()) continue;
        for (const auto& input : inputs) {
            if (input.second.empty()) continue;
            boost::system::error_code equivalentError;
            const bool equivalent =
                fs::equivalent(output.second, input.second, equivalentError);
            if (equivalentError !=
                    boost::system::errc::no_such_file_or_directory &&
                equivalentError) {
                if (error) {
                    *error = "cannot compare " + output.first + " output and " +
                        input.first + " input: " + equivalentError.message();
                }
                return false;
            }
            if (equivalent) {
                if (error) {
                    *error = output.first + " output overlaps " + input.first +
                        " input through the same filesystem object: " +
                        NormalizedDirectoryEntryPath(output.second);
                }
                return false;
            }
        }
        for (const std::string& normalized :
             NormalizedPathForms(output.second)) {
            const auto input = inputLabelsByPath.find(normalized);
            if (input != inputLabelsByPath.end()) {
                if (error) {
                    *error = output.first + " output overlaps " +
                        input->second + " input: " + normalized;
                }
                return false;
            }
        }
    }
    if (error) error->clear();
    return true;
}

bool CheckOutputsOutsideInputDirectories(
    const std::vector<std::pair<std::string, std::string>>& outputs,
    const std::vector<std::pair<std::string, std::string>>& inputs,
    std::string* error) {
    for (const auto& input : inputs) {
        if (input.second.empty()) continue;
        boost::system::error_code directoryError;
        const bool directoryInput =
            fs::is_directory(input.second, directoryError);
        if (directoryError || !directoryInput) continue;
        const fs::path directory(NormalizedAbsolutePath(input.second));
        for (const auto& output : outputs) {
            if (output.second.empty()) continue;
            for (const std::string& normalized :
                 NormalizedPathForms(output.second)) {
                const fs::path candidate(normalized);
                if (!PathIsWithin(directory, candidate)) continue;
                if (error) {
                    *error = output.first + " output is inside the " +
                        input.first + " input directory: " +
                        candidate.generic_string();
                }
                return false;
            }
        }
    }
    if (error) error->clear();
    return true;
}

bool LoadGroundTruthPoses(const std::string& path,
                          CommandOptions::GroundTruthKeyType keyType,
                          std::vector<GroundTruthPose>* poses,
                          bool* indexBased,
                          std::string* error) {
    if (!poses || !indexBased) {
        if (error) *error = "null ground-truth pose output";
        return false;
    }
    std::ifstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open ground-truth pose file: " + path;
        return false;
    }

    poses->clear();
    std::string line;
    std::size_t lineNumber = 0;
    while (std::getline(stream, line)) {
        ++lineNumber;
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);
        const std::size_t firstValue = line.find_first_not_of(" \t\r\n");
        if (firstValue == std::string::npos) continue;
        std::istringstream values(line);
        GroundTruthPose pose;
        double tx = 0.0, ty = 0.0, tz = 0.0;
        double qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;
        if (!(values >> pose.key >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) {
            if (error) {
                *error = "invalid ground-truth pose row at line " +
                    std::to_string(lineNumber) + ": expected 8 numeric values";
            }
            return false;
        }
        std::string trailing;
        if (values >> trailing) {
            if (error) {
                *error = "invalid ground-truth pose row at line " +
                    std::to_string(lineNumber) + ": unexpected trailing value";
            }
            return false;
        }
        if (!std::isfinite(pose.key) || !std::isfinite(tx) ||
            !std::isfinite(ty) || !std::isfinite(tz) || !std::isfinite(qx) ||
            !std::isfinite(qy) || !std::isfinite(qz) || !std::isfinite(qw)) {
            if (error) {
                *error = "ground-truth pose file contains non-finite values "
                    "at line " + std::to_string(lineNumber);
            }
            return false;
        }
        const bool integerKey =
            std::abs(pose.key - std::round(pose.key)) <= 1e-4;
        if (keyType == CommandOptions::GroundTruthKeyType::FRAME &&
            (!integerKey || pose.key < 0.0 ||
             pose.key > static_cast<double>(std::numeric_limits<int>::max()))) {
            if (error) {
                *error = "ground-truth frame key is not a non-negative int "
                    "at line " + std::to_string(lineNumber);
            }
            return false;
        }
        Eigen::Quaterniond quaternion(qw, qx, qy, qz);
        if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f) {
            if (error) {
                *error = "ground-truth pose file contains an invalid quaternion "
                    "at line " + std::to_string(lineNumber);
            }
            return false;
        }
        quaternion.normalize();
        pose.frame_index = integerKey && pose.key >= 0.0 &&
                pose.key <= static_cast<double>(
                    std::numeric_limits<int>::max())
            ? static_cast<int>(std::lround(pose.key)) : -1;
        pose.camera_x = tx;
        pose.camera_y = ty;
        pose.camera_z = tz;
        pose.quaternion_x = quaternion.x();
        pose.quaternion_y = quaternion.y();
        pose.quaternion_z = quaternion.z();
        pose.quaternion_w = quaternion.w();
        poses->push_back(pose);
    }
    if (poses->size() < 3) {
        if (error) *error = "ground-truth pose file contains fewer than 3 poses";
        return false;
    }
    std::sort(poses->begin(), poses->end(),
              [](const GroundTruthPose& left, const GroundTruthPose& right) {
                  return left.key < right.key;
              });
    *indexBased = keyType == CommandOptions::GroundTruthKeyType::FRAME;
    if (keyType == CommandOptions::GroundTruthKeyType::AUTO) {
        *indexBased = true;
        for (const GroundTruthPose& pose : *poses) {
            if (pose.frame_index < 0) {
                *indexBased = false;
                break;
            }
        }
    }
    if (error) error->clear();
    return true;
}

int NearestInputFrameIndex(const std::vector<double>& timestamps,
                           double timestamp,
                           double fps) {
    if (!timestamps.empty() && std::isfinite(timestamp)) {
        auto lower = std::lower_bound(timestamps.begin(), timestamps.end(), timestamp);
        if (lower == timestamps.begin()) return 0;
        if (lower == timestamps.end()) {
            return static_cast<int>(timestamps.size() - 1);
        }
        const std::size_t right = static_cast<std::size_t>(
            lower - timestamps.begin());
        const std::size_t left = right - 1;
        return std::abs(timestamps[left] - timestamp) <=
                       std::abs(timestamps[right] - timestamp)
                   ? static_cast<int>(left)
                   : static_cast<int>(right);
    }
    if (!std::isfinite(timestamp) || !std::isfinite(fps) || fps <= 0.0) {
        return -1;
    }
    return std::max(0, static_cast<int>(std::lround(timestamp * fps)));
}

const GroundTruthPose* FindGroundTruthPose(
    const std::vector<GroundTruthPose>& poses,
    bool indexBased,
    int sourceFrame,
    double timestamp) {
    if (poses.empty()) return nullptr;
    if (indexBased && sourceFrame >= 0) {
        const GroundTruthPose* best = nullptr;
        int bestDistance = std::numeric_limits<int>::max();
        for (const GroundTruthPose& pose : poses) {
            const int distance = std::abs(pose.frame_index - sourceFrame);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = &pose;
            }
        }
        return best && bestDistance <= 2 ? best : nullptr;
    }

    const GroundTruthPose* best = nullptr;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (const GroundTruthPose& pose : poses) {
        const double distance = std::abs(pose.key - timestamp);
        if (distance < bestDistance) {
            bestDistance = distance;
            best = &pose;
        }
    }
    return best && bestDistance <= 0.06 ? best : nullptr;
}

bool FindNearestTimestampIndex(const std::vector<double>& timestamps,
                               double timestamp,
                               int* index,
                               double* absoluteError) {
    if (!index || !absoluteError || timestamps.empty() ||
        !std::isfinite(timestamp)) {
        return false;
    }
    const auto right = std::lower_bound(
        timestamps.begin(), timestamps.end(), timestamp);
    std::size_t nearest = 0;
    if (right == timestamps.begin()) {
        nearest = 0;
    } else if (right == timestamps.end()) {
        nearest = timestamps.size() - 1;
    } else {
        const std::size_t rightIndex = static_cast<std::size_t>(
            right - timestamps.begin());
        const std::size_t leftIndex = rightIndex - 1;
        nearest = std::abs(timestamps[leftIndex] - timestamp) <=
                          std::abs(timestamps[rightIndex] - timestamp)
            ? leftIndex : rightIndex;
    }
    if (nearest > static_cast<std::size_t>(
                      std::numeric_limits<int>::max())) {
        return false;
    }
    *index = static_cast<int>(nearest);
    *absoluteError = std::abs(timestamps[nearest] - timestamp);
    return std::isfinite(*absoluteError);
}

bool MatchKeyframesToGroundTruth(
    const std::vector<ORB_SLAM3::Map*>& maps,
    const std::vector<GroundTruthPose>& poses,
    bool indexBased,
    const std::vector<double>& timestamps,
    double maximumTimeErrorS,
    std::vector<GroundTruthKeyframeMatch>* matches,
    GroundTruthKeyframeMatchReport* report,
    std::string* error) {
    if (maps.empty() || !matches || !report) {
        if (error) *error = "null ground-truth keyframe matching input";
        return false;
    }
    if (!std::isfinite(maximumTimeErrorS) || maximumTimeErrorS < 0.0) {
        if (error) *error = "invalid ground-truth time tolerance";
        return false;
    }
    if (indexBased && timestamps.empty()) {
        if (error) {
            *error = "frame-index ground truth requires --timestamps for "
                     "strict keyframe matching";
        }
        return false;
    }

    std::map<int, const GroundTruthPose*> posesByFrame;
    if (indexBased) {
        for (const GroundTruthPose& pose : poses) {
            if (!posesByFrame.emplace(pose.frame_index, &pose).second) {
                if (error) {
                    *error = "ground-truth pose file contains duplicate frame " +
                        std::to_string(pose.frame_index);
                }
                return false;
            }
        }
    } else {
        for (std::size_t index = 1; index < poses.size(); ++index) {
            if (poses[index].key == poses[index - 1].key) {
                if (error) {
                    *error = "ground-truth pose file contains duplicate timestamp";
                }
                return false;
            }
        }
    }

    matches->clear();
    *report = GroundTruthKeyframeMatchReport();
    std::vector<ORB_SLAM3::KeyFrame*> keyframes;
    for (ORB_SLAM3::Map* map : maps) {
        if (!map) continue;
        const std::vector<ORB_SLAM3::KeyFrame*> mapKeyframes =
            map->GetAllKeyFrames();
        for (ORB_SLAM3::KeyFrame* keyframe : mapKeyframes) {
            if (keyframe && keyframe->GetMap() == map) {
                keyframes.push_back(keyframe);
            }
        }
    }
    std::sort(keyframes.begin(), keyframes.end(),
              [](const ORB_SLAM3::KeyFrame* left,
                 const ORB_SLAM3::KeyFrame* right) {
                  if (!left) return right != nullptr;
                  if (!right) return false;
                  if (left->mTimeStamp != right->mTimeStamp) {
                      return left->mTimeStamp < right->mTimeStamp;
                  }
                  return left->mnId < right->mnId;
              });

    for (ORB_SLAM3::KeyFrame* keyframe : keyframes) {
        if (!keyframe || keyframe->isBad()) continue;
        ++report->total_keyframes;
        if (!std::isfinite(keyframe->mTimeStamp)) {
            ++report->rejected_invalid_timestamp;
            continue;
        }

        GroundTruthKeyframeMatch match;
        match.keyframe = keyframe;
        if (indexBased) {
            if (!FindNearestTimestampIndex(
                    timestamps, keyframe->mTimeStamp, &match.source_frame,
                    &match.time_error_s)) {
                ++report->rejected_invalid_timestamp;
                continue;
            }
            if (match.time_error_s > maximumTimeErrorS) {
                ++report->rejected_timestamp_mismatch;
                continue;
            }
            const auto found = posesByFrame.find(match.source_frame);
            if (found == posesByFrame.end()) {
                ++report->rejected_missing_pose;
                continue;
            }
            match.pose = found->second;
        } else {
            const auto right = std::lower_bound(
                poses.begin(), poses.end(), keyframe->mTimeStamp,
                [](const GroundTruthPose& pose, double value) {
                    return pose.key < value;
                });
            const GroundTruthPose* nearest = nullptr;
            if (right == poses.begin()) {
                nearest = &poses.front();
            } else if (right == poses.end()) {
                nearest = &poses.back();
            } else {
                const GroundTruthPose& rightPose = *right;
                const GroundTruthPose& leftPose = *(right - 1);
                nearest = std::abs(leftPose.key - keyframe->mTimeStamp) <=
                                  std::abs(rightPose.key - keyframe->mTimeStamp)
                    ? &leftPose : &rightPose;
            }
            match.pose = nearest;
            match.time_error_s = nearest
                ? std::abs(nearest->key - keyframe->mTimeStamp)
                : std::numeric_limits<double>::infinity();
            if (!nearest) {
                ++report->rejected_missing_pose;
                continue;
            }
            if (match.time_error_s > maximumTimeErrorS) {
                ++report->rejected_timestamp_mismatch;
                continue;
            }
        }

        report->maximum_time_error_s = std::max(
            report->maximum_time_error_s, match.time_error_s);
        matches->push_back(match);
    }
    report->matched_keyframes = matches->size();
    if (matches->size() < 2) {
        if (error) {
            std::ostringstream message;
            message << "only " << matches->size()
                    << " keyframes matched ground truth exactly";
            *error = message.str();
        }
        return false;
    }
    if (error) error->clear();
    return true;
}

Eigen::Vector3d GroundTruthCameraCenter(const GroundTruthPose& pose) {
    return Eigen::Vector3d(pose.camera_x, pose.camera_y, pose.camera_z);
}

Eigen::Matrix3d GroundTruthWorldFromCameraRotation(
    const GroundTruthPose& pose) {
    Eigen::Quaterniond quaternion(
        static_cast<double>(pose.quaternion_w),
        static_cast<double>(pose.quaternion_x),
        static_cast<double>(pose.quaternion_y),
        static_cast<double>(pose.quaternion_z));
    quaternion.normalize();
    return quaternion.toRotationMatrix();
}

bool FitSimilarity(const std::vector<Eigen::Vector3f>& source,
                   const std::vector<Eigen::Vector3f>& target,
                   const std::vector<std::size_t>& indices,
                   float* scale,
                   Eigen::Matrix3f* rotation,
                   Eigen::Vector3f* translation,
                   std::string* error) {
    if (!scale || !rotation || !translation ||
        source.size() != target.size() || indices.size() < 3) {
        if (error) *error = "insufficient similarity correspondences";
        return false;
    }
    Eigen::Vector3f sourceMean = Eigen::Vector3f::Zero();
    Eigen::Vector3f targetMean = Eigen::Vector3f::Zero();
    for (const std::size_t index : indices) {
        if (index >= source.size() || !source[index].allFinite() ||
            !target[index].allFinite()) {
            if (error) *error = "similarity correspondences contain non-finite values";
            return false;
        }
        sourceMean += source[index];
        targetMean += target[index];
    }
    sourceMean /= static_cast<float>(indices.size());
    targetMean /= static_cast<float>(indices.size());

    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
    float sourceVariance = 0.0f;
    for (const std::size_t index : indices) {
        const Eigen::Vector3f sourceCentered = source[index] - sourceMean;
        const Eigen::Vector3f targetCentered = target[index] - targetMean;
        covariance += targetCentered * sourceCentered.transpose();
        sourceVariance += sourceCentered.squaredNorm();
    }
    covariance /= static_cast<float>(indices.size());
    sourceVariance /= static_cast<float>(indices.size());
    if (!std::isfinite(sourceVariance) || sourceVariance <= 1e-8f) {
        if (error) *error = "source trajectory is degenerate for similarity fitting";
        return false;
    }

    Eigen::JacobiSVD<Eigen::Matrix3f> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3f correction = Eigen::Matrix3f::Identity();
    if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0f) {
        correction(2, 2) = -1.0f;
    }
    *rotation = svd.matrixU() * correction * svd.matrixV().transpose();
    *scale = (svd.singularValues().dot(correction.diagonal())) /
             sourceVariance;
    *translation = targetMean - *scale * *rotation * sourceMean;
    if (!std::isfinite(*scale) || *scale <= 1e-6f || !rotation->allFinite() ||
        !translation->allFinite()) {
        if (error) *error = "similarity fitting produced an invalid transform";
        return false;
    }
    if (error) error->clear();
    return true;
}

bool EstimateSimilarity(const std::vector<Eigen::Vector3f>& source,
                        const std::vector<Eigen::Vector3f>& target,
                        SimilarityCalibration* calibration,
                        std::string* error) {
    if (!calibration || source.size() != target.size() || source.size() < 3) {
        if (error) *error = "insufficient similarity correspondences";
        return false;
    }
    const std::size_t count = source.size();
    for (std::size_t index = 0; index < count; ++index) {
        if (!source[index].allFinite() || !target[index].allFinite()) {
            if (error) *error = "similarity correspondences contain non-finite values";
            return false;
        }
    }

    const char* thresholdValue = std::getenv("ROOM_MAPPING_SIM3_INLIER_THRESHOLD");
    float threshold = 0.15f;
    if (thresholdValue && thresholdValue[0] != '\0') {
        try { threshold = std::stof(thresholdValue); } catch (...) {}
    }
    if (!std::isfinite(threshold) || threshold <= 0.0f) threshold = 0.15f;

    float bestScale = 1.0f;
    Eigen::Matrix3f bestRotation = Eigen::Matrix3f::Identity();
    Eigen::Vector3f bestTranslation = Eigen::Vector3f::Zero();
    std::size_t bestInliers = 0;
    float bestResidual = std::numeric_limits<float>::infinity();
    std::mt19937 generator(0x51A3u);
    std::uniform_int_distribution<std::size_t> distribution(0, count - 1);
    const std::size_t iterations = std::min<std::size_t>(512, count * 8);
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        std::vector<std::size_t> sample;
        sample.reserve(3);
        while (sample.size() < 3) {
            const std::size_t candidate = distribution(generator);
            if (std::find(sample.begin(), sample.end(), candidate) == sample.end()) {
                sample.push_back(candidate);
            }
        }
        float candidateScale = 1.0f;
        Eigen::Matrix3f candidateRotation = Eigen::Matrix3f::Identity();
        Eigen::Vector3f candidateTranslation = Eigen::Vector3f::Zero();
        if (!FitSimilarity(source, target, sample, &candidateScale,
                           &candidateRotation, &candidateTranslation, nullptr)) {
            continue;
        }
        std::size_t inliers = 0;
        float residualSum = 0.0f;
        for (std::size_t index = 0; index < count; ++index) {
            const float residual = (candidateScale * candidateRotation *
                                    source[index] + candidateTranslation -
                                    target[index]).norm();
            if (residual <= threshold) {
                ++inliers;
                residualSum += residual;
            }
        }
        if (inliers > bestInliers ||
            (inliers == bestInliers && residualSum < bestResidual)) {
            bestInliers = inliers;
            bestResidual = residualSum;
            bestScale = candidateScale;
            bestRotation = candidateRotation;
            bestTranslation = candidateTranslation;
        }
    }

    if (bestInliers < std::min<std::size_t>(6, count)) {
        if (error) *error = "RANSAC could not find a valid similarity model";
        return false;
    }
    std::vector<std::size_t> inlierIndices;
    inlierIndices.reserve(bestInliers);
    for (std::size_t index = 0; index < count; ++index) {
        const float residual = (bestScale * bestRotation * source[index] +
                                bestTranslation - target[index]).norm();
        if (residual <= threshold) inlierIndices.push_back(index);
    }
    if (!FitSimilarity(source, target, inlierIndices, &bestScale,
                       &bestRotation, &bestTranslation, error)) return false;

    std::vector<float> residuals;
    residuals.reserve(count);
    float squaredResidual = 0.0f;
    for (std::size_t index = 0; index < count; ++index) {
        const float residual =
            (bestScale * bestRotation * source[index] + bestTranslation -
             target[index]).norm();
        if (!std::isfinite(residual)) {
            if (error) *error = "similarity fitting produced a non-finite residual";
            return false;
        }
        residuals.push_back(residual);
        squaredResidual += residual * residual;
    }
    std::sort(residuals.begin(), residuals.end());
    const std::size_t p95Index = static_cast<std::size_t>(
        std::lround(0.95 * static_cast<double>(residuals.size() - 1)));
    calibration->valid = true;
    calibration->matched_keyframes = count;
    calibration->inlier_keyframes = inlierIndices.size();
    calibration->inlier_threshold_m = threshold;
    calibration->scale = bestScale;
    calibration->rotation = bestRotation;
    calibration->translation = bestTranslation;
    float inlierSquaredResidual = 0.0f;
    std::vector<float> inlierResiduals;
    inlierResiduals.reserve(inlierIndices.size());
    for (const std::size_t index : inlierIndices) {
        const float residual = (bestScale * bestRotation * source[index] +
                                bestTranslation - target[index]).norm();
        inlierResiduals.push_back(residual);
        inlierSquaredResidual += residual * residual;
    }
    std::sort(inlierResiduals.begin(), inlierResiduals.end());
    const std::size_t inlierP95Index = static_cast<std::size_t>(
        std::lround(0.95 * static_cast<double>(inlierResiduals.size() - 1)));
    calibration->inlier_rmse_m = std::sqrt(
        inlierSquaredResidual / static_cast<float>(inlierIndices.size()));
    calibration->inlier_p95_m = inlierResiduals[inlierP95Index];
    calibration->center_rmse_m =
        std::sqrt(squaredResidual / static_cast<float>(count));
    calibration->center_p95_m = residuals[p95Index];
    if (error) error->clear();
    return true;
}

bool CalibrateMapToGroundTruth(
    ORB_SLAM3::Map* map,
    const std::vector<GroundTruthPose>& poses,
    bool indexBased,
    const std::vector<double>& timestamps,
    double fps,
    SimilarityCalibration* calibration,
    std::string* error) {
    if (!map || !calibration) {
        if (error) *error = "null map or similarity calibration output";
        return false;
    }
    const std::vector<ORB_SLAM3::KeyFrame*> keyframes = map->GetAllKeyFrames();
    calibration->total_keyframes = 0;
    std::vector<Eigen::Vector3f> source;
    std::vector<Eigen::Vector3f> target;
    for (ORB_SLAM3::KeyFrame* keyframe : keyframes) {
        if (!keyframe || keyframe->isBad()) continue;
        ++calibration->total_keyframes;
        const int sourceFrame = NearestInputFrameIndex(
            timestamps, keyframe->mTimeStamp, fps);
        const GroundTruthPose* pose = FindGroundTruthPose(
            poses, indexBased, sourceFrame, keyframe->mTimeStamp);
        if (!pose) continue;
        const Eigen::Vector3f localCenter = keyframe->GetPoseInverse().translation();
        const Eigen::Vector3f trueCenter(
            pose->camera_x, pose->camera_y, pose->camera_z);
        if (!localCenter.allFinite() || !trueCenter.allFinite()) continue;
        source.push_back(localCenter);
        target.push_back(trueCenter);
    }
    if (source.size() < 6) {
        if (error) {
            std::ostringstream message;
            message << "only " << source.size()
                    << " keyframes could be matched to ground truth";
            *error = message.str();
        }
        return false;
    }
    if (!EstimateSimilarity(source, target, calibration, error)) return false;
    calibration->matched_keyframes = source.size();
    return true;
}

bool WriteSimilarityReport(const std::string& path,
                           const SimilarityCalibration& calibration,
                           std::string* error) {
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open similarity report: " + path;
        return false;
    }
    stream << std::setprecision(9) << std::fixed;
    stream << "matched_keyframes " << calibration.matched_keyframes << "\n"
           << "total_keyframes " << calibration.total_keyframes << "\n"
           << "inlier_keyframes " << calibration.inlier_keyframes << "\n"
           << "rejected_keyframes "
           << (calibration.matched_keyframes >= calibration.inlier_keyframes
                   ? calibration.matched_keyframes - calibration.inlier_keyframes
                   : 0)
           << "\n"
           << "inlier_threshold_m " << calibration.inlier_threshold_m << "\n"
           << "inlier_rmse_m " << calibration.inlier_rmse_m << "\n"
           << "inlier_p95_m " << calibration.inlier_p95_m << "\n"
           << "scale " << calibration.scale << "\n"
           << "translation " << calibration.translation.x() << " "
           << calibration.translation.y() << " "
           << calibration.translation.z() << "\n"
           << "center_rmse_m " << calibration.center_rmse_m << "\n"
           << "center_p95_m " << calibration.center_p95_m << "\n"
           << "rotation_row0 " << calibration.rotation(0, 0) << " "
           << calibration.rotation(0, 1) << " " << calibration.rotation(0, 2) << "\n"
           << "rotation_row1 " << calibration.rotation(1, 0) << " "
           << calibration.rotation(1, 1) << " " << calibration.rotation(1, 2) << "\n"
           << "rotation_row2 " << calibration.rotation(2, 0) << " "
           << calibration.rotation(2, 1) << " " << calibration.rotation(2, 2) << "\n";
    if (!stream.good()) {
        if (error) *error = "failed while writing similarity report";
        return false;
    }
    if (error) error->clear();
    return true;
}

bool InputExists(const std::string& path) {
    boost::system::error_code error;
    return fs::exists(path, error) && !error;
}

bool ReadNumber(const cv::FileStorage& settings,
                const std::string& key,
                double* value) {
    if (!value) return false;
    const cv::FileNode node = settings[key];
    if (node.empty() || (!node.isInt() && !node.isReal())) return false;
    const double parsed = node.real();
    if (!std::isfinite(parsed)) return false;
    *value = parsed;
    return true;
}

bool ReadNumberEither(const cv::FileStorage& settings,
                      const std::string& primary,
                      const std::string& fallback,
                      double* value) {
    return ReadNumber(settings, primary, value) ||
           ReadNumber(settings, fallback, value);
}

bool ReadRequiredNumberEither(const cv::FileStorage& settings,
                              const std::string& primary,
                              const std::string& fallback,
                              double* value,
                              std::string* error) {
    if (ReadNumberEither(settings, primary, fallback, value)) return true;
    if (error) *error = "missing or invalid " + primary;
    return false;
}

int PositiveInt(double value, int fallback, int minimum, int maximum) {
    if (!std::isfinite(value)) return fallback;
    const int rounded = static_cast<int>(std::lround(value));
    return std::max(minimum, std::min(maximum, rounded));
}

bool LoadRuntimeSettings(const std::string& path,
                         const cv::Size& inputSize,
                         RuntimeSettings* output,
                         std::string* error) {
    if (!output) {
        if (error) *error = "null runtime settings output";
        return false;
    }
    cv::FileStorage settings(path, cv::FileStorage::READ);
    if (!settings.isOpened()) {
        if (error) *error = "cannot open settings: " + path;
        return false;
    }
    const cv::FileNode atlasSaveNode = settings["System.SaveAtlasToFile"];
    if (!atlasSaveNode.empty() && atlasSaveNode.isString() &&
        !atlasSaveNode.string().empty()) {
        if (error) {
            *error = "System.SaveAtlasToFile is not supported by "
                     "visual_localization because it writes an implicit .osa "
                     "file outside the declared output paths";
        }
        return false;
    }

    const cv::FileNode cameraTypeNode = settings["Camera.type"];
    if (!cameraTypeNode.empty() && cameraTypeNode.isString()) {
        std::string cameraType = cameraTypeNode.string();
        std::transform(cameraType.begin(), cameraType.end(), cameraType.begin(),
                       [](unsigned char character) {
                           return static_cast<char>(std::tolower(character));
                       });
        output->pinhole_camera = cameraType == "pinhole";
    }

    double value = 0.0;
    if (!ReadRequiredNumberEither(settings, "Camera1.fx", "Camera.fx",
                                  &value, error)) return false;
    output->camera.fx = static_cast<float>(value);
    if (!ReadRequiredNumberEither(settings, "Camera1.fy", "Camera.fy",
                                  &value, error)) return false;
    output->camera.fy = static_cast<float>(value);
    if (!ReadRequiredNumberEither(settings, "Camera1.cx", "Camera.cx",
                                  &value, error)) return false;
    output->camera.cx = static_cast<float>(value);
    if (!ReadRequiredNumberEither(settings, "Camera1.cy", "Camera.cy",
                                  &value, error)) return false;
    output->camera.cy = static_cast<float>(value);

    if (!ReadNumber(settings, "Camera.width", &value)) {
        output->original_width = inputSize.width;
    } else {
        output->original_width = PositiveInt(value, inputSize.width, 1, 100000);
    }
    if (!ReadNumber(settings, "Camera.height", &value)) {
        output->original_height = inputSize.height;
    } else {
        output->original_height = PositiveInt(value, inputSize.height, 1, 100000);
    }

    int effectiveWidth = output->original_width;
    int effectiveHeight = output->original_height;
    if (ReadNumber(settings, "Camera.newWidth", &value)) {
        effectiveWidth = PositiveInt(value, effectiveWidth, 1, 100000);
    }
    if (ReadNumber(settings, "Camera.newHeight", &value)) {
        effectiveHeight = PositiveInt(value, effectiveHeight, 1, 100000);
    }
    if (output->original_width > 0 && output->original_height > 0) {
        output->camera.fx *= static_cast<float>(effectiveWidth) /
                             static_cast<float>(output->original_width);
        output->camera.cx *= static_cast<float>(effectiveWidth) /
                             static_cast<float>(output->original_width);
        output->camera.fy *= static_cast<float>(effectiveHeight) /
                             static_cast<float>(output->original_height);
        output->camera.cy *= static_cast<float>(effectiveHeight) /
                             static_cast<float>(output->original_height);
    }
    output->camera.width = effectiveWidth;
    output->camera.height = effectiveHeight;

    // Pinhole distortion is retained for solvePnP.  An absent distortion
    // block means an ideal camera, which is also how ORB-SLAM3 treats it.
    const cv::FileNode k1Node = settings["Camera1.k1"].empty()
        ? settings["Camera.k1"] : settings["Camera1.k1"];
    if (!k1Node.empty()) {
        const char* keys[] = {"Camera1.k1", "Camera1.k2", "Camera1.p1",
                              "Camera1.p2", "Camera1.k3"};
        const char* fallbacks[] = {"Camera.k1", "Camera.k2", "Camera.p1",
                                   "Camera.p2", "Camera.k3"};
        output->camera.distortion.clear();
        for (int index = 0; index < 5; ++index) {
            double coefficient = 0.0;
            if (!ReadNumberEither(settings, keys[index], fallbacks[index],
                                  &coefficient)) {
                if (index < 4) coefficient = 0.0;
                else break;
            }
            output->camera.distortion.push_back(static_cast<float>(coefficient));
        }
    } else {
        output->camera.distortion.clear();
    }

    if (ReadNumber(settings, "Camera.fps", &value) && value > 0.0) {
        output->fps = value;
    }
    if (ReadNumber(settings, "Camera.RGB", &value)) output->rgb = value != 0.0;
    if (ReadNumber(settings, "RGBD.DepthMapFactor", &value) &&
        std::isfinite(value) && std::abs(value) > 1e-8) {
        output->depth_map_factor = static_cast<float>(value);
    }
    if (ReadNumber(settings, "ORBextractor.nFeatures", &value)) {
        output->orb_features = PositiveInt(value, 2000, 100, 20000);
    }
    if (ReadNumber(settings, "ORBextractor.scaleFactor", &value) && value > 1.0) {
        output->orb_scale_factor = static_cast<float>(value);
    }
    if (ReadNumber(settings, "ORBextractor.nLevels", &value)) {
        output->orb_levels = PositiveInt(value, 8, 1, 16);
    }
    if (ReadNumber(settings, "ORBextractor.iniThFAST", &value)) {
        output->orb_initial_fast_threshold = PositiveInt(value, 20, 1, 100);
    }
    if (ReadNumber(settings, "ORBextractor.minThFAST", &value)) {
        output->orb_minimum_fast_threshold = PositiveInt(value, 7, 1, 100);
    }

    if (output->camera.fx <= 0.0f || output->camera.fy <= 0.0f ||
        output->camera.width <= 0 || output->camera.height <= 0) {
        if (error) *error = "camera calibration is invalid";
        return false;
    }
    if (error) error->clear();
    return true;
}

cv::Mat PrepareGray(const cv::Mat& image, const RuntimeSettings& settings) {
    cv::Mat resized = image;
    if (image.size() != cv::Size(settings.camera.width, settings.camera.height)) {
        cv::resize(image, resized,
                   cv::Size(settings.camera.width, settings.camera.height));
    }
    cv::Mat gray;
    if (resized.channels() == 1) {
        gray = resized;
    } else if (resized.channels() == 3) {
        cv::cvtColor(resized, gray,
                     settings.rgb ? cv::COLOR_RGB2GRAY : cv::COLOR_BGR2GRAY);
    } else if (resized.channels() == 4) {
        cv::cvtColor(resized, gray,
                     settings.rgb ? cv::COLOR_RGBA2GRAY : cv::COLOR_BGRA2GRAY);
    }
    if (gray.empty() || gray.type() != CV_8UC1) return cv::Mat();
    return gray;
}

cv::Mat PrepareDepthMeters(const cv::Mat& depth,
                           const RuntimeSettings& settings) {
    if (depth.empty()) return cv::Mat();
    cv::Mat resized = depth;
    if (depth.size() != cv::Size(settings.camera.width, settings.camera.height)) {
        cv::resize(depth, resized,
                   cv::Size(settings.camera.width, settings.camera.height),
                   0.0, 0.0, cv::INTER_NEAREST);
    }
    cv::Mat meters;
    const float scale = (std::isfinite(settings.depth_map_factor) &&
                         std::abs(settings.depth_map_factor) > 1e-8f)
        ? 1.0f / settings.depth_map_factor : 1.0f;
    resized.convertTo(meters, CV_32F, scale);
    return meters;
}

float DepthSample(const cv::Mat& depthMeters, int x, int y) {
    if (depthMeters.empty() || depthMeters.type() != CV_32F) return 0.0f;
    const int radius = 1;
    std::vector<float> samples;
    samples.reserve(9);
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const int sampleX = x + dx;
            const int sampleY = y + dy;
            if (sampleX < 0 || sampleX >= depthMeters.cols ||
                sampleY < 0 || sampleY >= depthMeters.rows) {
                continue;
            }
            const float value = depthMeters.at<float>(sampleY, sampleX);
            if (std::isfinite(value) && value > 0.05f) samples.push_back(value);
        }
    }
    if (samples.empty()) return 0.0f;
    std::nth_element(samples.begin(),
                     samples.begin() + samples.size() / 2,
                     samples.end());
    return samples[samples.size() / 2];
}

ORB_SLAM3::System::eSensor SensorFor(const CommandOptions& options) {
    if (!options.imu.empty()) {
        return options.depth.empty() ? ORB_SLAM3::System::IMU_MONOCULAR
                                     : ORB_SLAM3::System::IMU_RGBD;
    }
    return options.depth.empty() ? ORB_SLAM3::System::MONOCULAR
                                 : ORB_SLAM3::System::RGBD;
}

bool CheckCommonInputs(const std::string& rgbPath,
                       const CommandOptions& options,
                       std::string* error) {
    if (!InputExists(rgbPath)) {
        if (error) *error = "RGB input does not exist: " + rgbPath;
        return false;
    }
    if (!options.depth.empty() && !InputExists(options.depth)) {
        if (error) *error = "depth input does not exist: " + options.depth;
        return false;
    }
    if (!options.timestamps.empty() && !FileExists(options.timestamps)) {
        if (error) *error = "timestamp file does not exist: " + options.timestamps;
        return false;
    }
    if (!options.imu.empty() && !FileExists(options.imu)) {
        if (error) *error = "IMU file does not exist: " + options.imu;
        return false;
    }
    if (!options.imu.empty() && options.timestamps.empty()) {
        if (error) *error = "--imu requires --timestamps";
        return false;
    }
    if (!options.gt_poses.empty() && !FileExists(options.gt_poses)) {
        if (error) *error = "GT pose file does not exist: " + options.gt_poses;
        return false;
    }
    return true;
}

bool LoadFrameTimestamps(const std::string& path,
                         const FrameInput& input,
                         std::vector<double>* values,
                         std::string* error) {
    if (!values) return false;
    values->clear();
    if (path.empty()) return true;
    ORB_SLAM3::FrameTimestampSequence sequence;
    if (!sequence.Load(path, input.FrameCount(), error)) return false;
    *values = sequence.Values();
    return true;
}

bool ParseIntArgument(const std::string& value, int* output) {
    if (!output) return false;
    try {
        std::size_t consumed = 0;
        const int parsed = std::stoi(value, &consumed);
        if (consumed != value.size()) return false;
        *output = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseSizeArgument(const std::string& value, std::size_t* output) {
    if (!output) return false;
    try {
        std::size_t consumed = 0;
        const unsigned long long parsed = std::stoull(value, &consumed);
        if (consumed != value.size()) return false;
        *output = static_cast<std::size_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseFloatArgument(const std::string& value, float* output) {
    if (!output) return false;
    try {
        std::size_t consumed = 0;
        const float parsed = std::stof(value, &consumed);
        if (consumed != value.size() || !std::isfinite(parsed)) return false;
        *output = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseOptions(int argc, char** argv, int first, CommandOptions* options,
                  std::string* error) {
    if (!options) return false;
    bool sawKeyframeIndexPath = false;
    bool sawNoKeyframeIndex = false;
    for (int index = first; index < argc; ++index) {
        const std::string argument = argv[index];
        auto NeedValue = [&](std::string* value) -> bool {
            if (index + 1 >= argc) {
                if (error) *error = argument + " requires a value";
                return false;
            }
            *value = argv[++index];
            return true;
        };
        std::string value;
        int integer = 0;
        if (argument == "--rgbd") {
            if (!NeedValue(&options->depth)) return false;
        } else if (argument == "--timestamps") {
            if (!NeedValue(&options->timestamps)) return false;
        } else if (argument == "--imu") {
            if (!NeedValue(&options->imu)) return false;
        } else if (argument == "--gt-poses") {
            if (!NeedValue(&options->gt_poses) || options->gt_poses.empty()) {
                if (error) *error = "--gt-poses requires a non-empty path";
                return false;
            }
            options->gt_poses_provided = true;
        } else if (argument == "--gt-key") {
            if (!NeedValue(&value)) return false;
            if (value == "auto") {
                options->gt_key_type =
                    CommandOptions::GroundTruthKeyType::AUTO;
            } else if (value == "frame") {
                options->gt_key_type =
                    CommandOptions::GroundTruthKeyType::FRAME;
            } else if (value == "timestamp") {
                options->gt_key_type =
                    CommandOptions::GroundTruthKeyType::TIMESTAMP;
            } else {
                if (error) *error = "invalid --gt-key; use auto, frame, or timestamp";
                return false;
            }
        } else if (argument == "--gt-report") {
            if (!NeedValue(&options->gt_report)) return false;
        } else if (argument == "--gt-map-report") {
            if (!NeedValue(&options->gt_map_report)) return false;
        } else if (argument == "--gt-map-min-observations") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 2) {
                if (error) *error = "invalid --gt-map-min-observations";
                return false;
            }
            options->gt_map_minimum_observations = integer;
        } else if (argument == "--gt-map-min-parallax") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->gt_map_minimum_parallax_deg) ||
                options->gt_map_minimum_parallax_deg <= 0.0f ||
                options->gt_map_minimum_parallax_deg >= 180.0f) {
                if (error) *error = "invalid --gt-map-min-parallax";
                return false;
            }
        } else if (argument == "--gt-map-max-rmse") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->gt_map_maximum_reprojection_rmse_px) ||
                options->gt_map_maximum_reprojection_rmse_px <= 0.0f) {
                if (error) *error = "invalid --gt-map-max-rmse";
                return false;
            }
        } else if (argument == "--gt-map-max-error") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->gt_map_maximum_reprojection_error_px) ||
                options->gt_map_maximum_reprojection_error_px <= 0.0f) {
                if (error) *error = "invalid --gt-map-max-error";
                return false;
            }
        } else if (argument == "--gt-map-min-depth") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->gt_map_minimum_depth_m) ||
                options->gt_map_minimum_depth_m <= 0.0f) {
                if (error) *error = "invalid --gt-map-min-depth";
                return false;
            }
        } else if (argument == "--gt-map-max-depth") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->gt_map_maximum_depth_m) ||
                options->gt_map_maximum_depth_m <= 0.0f) {
                if (error) *error = "invalid --gt-map-max-depth";
                return false;
            }
        } else if (argument == "--gt-map-max-time-error") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->gt_map_maximum_time_error_s) ||
                options->gt_map_maximum_time_error_s < 0.0f) {
                if (error) *error = "invalid --gt-map-max-time-error";
                return false;
            }
        } else if (argument == "--slam-trajectory-output") {
            if (!NeedValue(&options->slam_trajectory_output)) return false;
        } else if (argument == "--map-vio-history-output") {
            if (!NeedValue(&options->map_vio_history_output) ||
                options->map_vio_history_output.empty()) {
                if (error) *error =
                    "--map-vio-history-output requires a non-empty path";
                return false;
            }
        } else if (argument == "--closed-gap-trajectory-output") {
            if (!NeedValue(&options->closed_gap_trajectory_output)) {
                return false;
            }
            options->finalized_update_replay = true;
        } else if (argument == "--exploration-submap-output") {
            if (!NeedValue(&options->exploration_submap_output) ||
                options->exploration_submap_output.empty()) {
                if (error) *error =
                    "--exploration-submap-output requires a non-empty path";
                return false;
            }
        } else if (argument == "--finalized-observations-output") {
            if (!NeedValue(&options->finalized_observations_output) ||
                options->finalized_observations_output.empty()) {
                if (error) *error =
                    "--finalized-observations-output requires a non-empty path";
                return false;
            }
            options->finalized_update_replay = true;
        } else if (argument == "--finalized-observation-update") {
            options->finalized_observation_update = true;
            options->finalized_update_replay = true;
        
        } else if (argument == "--atlas-output") {
            if (!NeedValue(&options->atlas_output) ||
                options->atlas_output.empty()) {
                if (error) *error = "--atlas-output requires a non-empty path";
                return false;
            }
        } else if (argument == "--atlas-load") {
            if (!NeedValue(&options->atlas_load) ||
                options->atlas_load.empty()) {
                if (error) *error = "--atlas-load requires a non-empty path";
                return false;
            }
        } else if (argument == "--max-features") {
            if (!NeedValue(&value) || !ParseSizeArgument(value, &options->max_features) ||
                options->max_features == 0) {
                if (error) *error = "invalid --max-features";
                return false;
            }
        } else if (argument == "--min-observations") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) || integer < 0) {
                if (error) *error = "invalid --min-observations";
                return false;
            }
            options->minimum_observations = integer;
        } else if (argument == "--no-landmark-geometry-gate") {
            options->landmark_geometry_gate = false;
        } else if (argument == "--landmark-geometry-ab-output") {
            if (!NeedValue(&options->landmark_geometry_ab_output)) {
                return false;
            }
        } else if (argument == "--landmark-geometry-diagnostics") {
            if (!NeedValue(&options->landmark_geometry_diagnostics)) {
                return false;
            }
        } else if (argument == "--landmark-geometry-strict-output") {
            if (!NeedValue(&options->landmark_geometry_strict_output)) {
                return false;
            }
        } else if (argument == "--landmark-geometry-strict-diagnostics") {
            if (!NeedValue(
                    &options->landmark_geometry_strict_diagnostics)) {
                return false;
            }
        } else if (argument ==
                   "--landmark-strict-distance-mad-multiplier") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->landmark_strict_distance_log_mad_multiplier) ||
                options->landmark_strict_distance_log_mad_multiplier < 0.0f) {
                if (error) {
                    *error =
                        "invalid --landmark-strict-distance-mad-multiplier";
                }
                return false;
            }
        } else if (argument == "--landmark-strict-min-distance-ratio") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->
                        landmark_strict_minimum_distance_outlier_ratio) ||
                options->landmark_strict_minimum_distance_outlier_ratio <
                    1.0f) {
                if (error) {
                    *error =
                        "invalid --landmark-strict-min-distance-ratio";
                }
                return false;
            }
        } else if (argument == "--landmark-min-parallax") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->landmark_minimum_parallax_deg) ||
                options->landmark_minimum_parallax_deg < 0.0f ||
                options->landmark_minimum_parallax_deg >= 180.0f) {
                if (error) *error = "invalid --landmark-min-parallax";
                return false;
            }
        } else if (argument == "--landmark-min-distance-group-samples") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(
                    value,
                    &options->landmark_minimum_distance_group_samples) ||
                options->landmark_minimum_distance_group_samples < 2) {
                if (error) {
                    *error =
                        "invalid --landmark-min-distance-group-samples";
                }
                return false;
            }
        } else if (argument == "--landmark-distance-mad-multiplier") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->landmark_distance_log_mad_multiplier) ||
                options->landmark_distance_log_mad_multiplier < 0.0f) {
                if (error) {
                    *error =
                        "invalid --landmark-distance-mad-multiplier";
                }
                return false;
            }
        } else if (argument == "--landmark-min-distance-ratio") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->landmark_minimum_distance_outlier_ratio) ||
                options->landmark_minimum_distance_outlier_ratio < 1.0f) {
                if (error) {
                    *error = "invalid --landmark-min-distance-ratio";
                }
                return false;
            }
        } else if (argument == "--min-inliers") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) || integer < 4) {
                if (error) *error = "invalid --min-inliers";
                return false;
            }
            options->minimum_inliers = integer;
        } else if (argument == "--failures-to-fallback") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) || integer < 1) {
                if (error) *error = "invalid --failures-to-fallback";
                return false;
            }
            options->failures_to_fallback = integer;
        } else if (argument == "--successes-to-recover") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) || integer < 1) {
                if (error) *error = "invalid --successes-to-recover";
                return false;
            }
            options->successes_to_recover = integer;
        } else if (argument == "--no-depth-gate") {
            options->depth_gate = false;
        } else if (argument == "--update-output") {
            if (!NeedValue(&options->update_output)) return false;
        } else if (argument == "--no-map-update") {
            options->disable_map_update = true;
        } else if (argument == "--min-update-confirmations") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --min-update-confirmations";
                return false;
            }
            options->minimum_update_confirmations = integer;
        } else if (argument == "--min-update-frame-gap") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --min-update-frame-gap";
                return false;
            }
            options->minimum_update_frame_gap = integer;
        } else if (argument == "--max-update-spread") {
            if (!NeedValue(&value)) return false;
            try {
                options->maximum_update_spread_m = std::stof(value);
            } catch (...) {
                options->maximum_update_spread_m = -1.0f;
            }
            if (!std::isfinite(options->maximum_update_spread_m) ||
                options->maximum_update_spread_m <= 0.0f) {
                if (error) *error = "invalid --max-update-spread";
                return false;
            }
        } else if (argument == "--max-update-descriptor-distance") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 0 || integer > 255) {
                if (error) *error =
                    "invalid --max-update-descriptor-distance";
                return false;
            }
            options->maximum_update_descriptor_distance = integer;
        } else if (argument == "--max-pending-update-clusters") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value, &options->maximum_pending_update_clusters)) {
                if (error) *error = "invalid --max-pending-update-clusters";
                return false;
            }
        } else if (argument == "--max-update-observations") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value, &options->maximum_update_observations) ||
                options->maximum_update_observations == 0) {
                if (error) *error = "invalid --max-update-observations";
                return false;
            }
        } else if (argument == "--lifecycle-failures-to-uncertain") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --lifecycle-failures-to-uncertain";
                return false;
            }
            options->lifecycle_failures_to_uncertain = integer;
        } else if (argument == "--lifecycle-failures-to-obsolete") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --lifecycle-failures-to-obsolete";
                return false;
            }
            options->lifecycle_failures_to_obsolete = integer;
        } else if (argument == "--lifecycle-successes-to-reactivate") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --lifecycle-successes-to-reactivate";
                return false;
            }
            options->lifecycle_successes_to_reactivate = integer;
        } else if (argument == "--lifecycle-min-failure-frame-gap") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error =
                    "invalid --lifecycle-min-failure-frame-gap";
                return false;
            }
            options->lifecycle_minimum_failure_frame_gap = integer;
        } else if (argument == "--lifecycle-keypoint-radius") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->lifecycle_keypoint_radius_px) ||
                options->lifecycle_keypoint_radius_px <= 0.0f) {
                if (error) *error = "invalid --lifecycle-keypoint-radius";
                return false;
            }
        } else if (argument == "--lifecycle-no-keypoint-gate") {
            options->lifecycle_nearby_keypoint_gate = false;
        } else if (argument == "--lifecycle-max-descriptor-distance") {
            if (!NeedValue(&value) ||
                !ParseIntArgument(value, &integer) || integer < 1 ||
                integer > 256) {
                if (error) *error =
                    "invalid --lifecycle-max-descriptor-distance";
                return false;
            }
            options->lifecycle_max_descriptor_distance = integer;
        } else if (argument == "--lifecycle-occlusion-tolerance") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->lifecycle_occlusion_tolerance_m) ||
                options->lifecycle_occlusion_tolerance_m <= 0.0f) {
                if (error) *error =
                    "invalid --lifecycle-occlusion-tolerance";
                return false;
            }
        } else if (argument == "--lifecycle-viewpoint-gate") {
            options->lifecycle_viewpoint_gate = true;
        } else if (argument == "--lifecycle-max-viewpoint-angle") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->lifecycle_max_viewpoint_angle_deg) ||
                options->lifecycle_max_viewpoint_angle_deg < 0.0f ||
                options->lifecycle_max_viewpoint_angle_deg > 180.0f) {
                if (error) {
                    *error = "invalid --lifecycle-max-viewpoint-angle";
                }
                return false;
            }
        } else if (argument == "--lifecycle-viewpoint-ab-output") {
            if (!NeedValue(&options->lifecycle_viewpoint_ab_output)) {
                return false;
            }
        } else if (argument == "--no-lifecycle-updates") {
            options->lifecycle_updates = false;
        } else if (argument == "--localization-ab-map") {
            if (!NeedValue(&value)) return false;
            const std::size_t separator = value.find('=');
            LocalizationAbMapSpec spec;
            if (separator == std::string::npos || separator == 0 ||
                separator + 1 >= value.size()) {
                if (error) {
                    *error =
                        "--localization-ab-map requires LABEL=FEATURE_MAP";
                }
                return false;
            }
            spec.label = value.substr(0, separator);
            spec.feature_map_path = value.substr(separator + 1);
            if (spec.label == "control" || spec.label == "reference" ||
                spec.label == "none" ||
                spec.label.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "0123456789_.-") != std::string::npos) {
                if (error) {
                    *error = "invalid --localization-ab-map label: " +
                        spec.label;
                }
                return false;
            }
            options->localization_ab_maps.push_back(std::move(spec));
        } else if (argument == "--localization-ab-report") {
            if (!NeedValue(&options->localization_ab_report)) return false;
        } else if (argument == "--reference-first-localization") {
            options->reference_first_localization = true;
        } else if (argument == "--localization-fallback-map") {
            if (!NeedValue(&value)) return false;
            const std::size_t separator = value.find('=');
            if (separator == std::string::npos || separator == 0 ||
                separator + 1 >= value.size()) {
                if (error) {
                    *error = "--localization-fallback-map requires "
                             "LABEL=FEATURE_MAP";
                }
                return false;
            }
            options->localization_fallback_map.label =
                value.substr(0, separator);
            options->localization_fallback_map.feature_map_path =
                value.substr(separator + 1);
            if (options->localization_fallback_map.label == "control" ||
                options->localization_fallback_map.label == "reference" ||
                options->localization_fallback_map.label == "none" ||
                options->localization_fallback_map.label.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "0123456789_.-") != std::string::npos) {
                if (error) {
                    *error = "invalid --localization-fallback-map label: " +
                        options->localization_fallback_map.label;
                }
                return false;
            }
        } else if (argument == "--reference-first-update-output") {
            if (!NeedValue(&options->reference_first_update_output)) {
                return false;
            }
        } else if (argument == "--pnp-match-report") {
            if (!NeedValue(&options->pnp_match_report)) return false;
        } else if (argument == "--no-publish-optimized-pose") {
            options->publish_optimized_pose = false;
        } else if (argument == "--publish-optimized-pose") {
            options->publish_optimized_pose = true;
        } else if (argument == "--pnp-window-size") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 0 || integer > 20) {
                if (error) *error = "invalid --pnp-window-size";
                return false;
            }
            options->pnp_window_size = integer;
        } else if (argument == "--pnp-window-max-residual") {
            if (!NeedValue(&value) || !ParseFloatArgument(
                    value, &options->pnp_window_max_translation_residual_m) ||
                options->pnp_window_max_translation_residual_m <= 0.0f) {
                if (error) *error = "invalid --pnp-window-max-residual";
                return false;
            }
        } else if (argument == "--pnp-window-max-rotation") {
            if (!NeedValue(&value) || !ParseFloatArgument(
                    value, &options->pnp_window_max_rotation_residual_deg) ||
                options->pnp_window_max_rotation_residual_deg <= 0.0f ||
                options->pnp_window_max_rotation_residual_deg > 180.0f) {
                if (error) *error = "invalid --pnp-window-max-rotation";
                return false;
            }
        } else if (argument == "--pnp-slam-max-translation") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->pnp_slam_max_translation_delta_m) ||
                options->pnp_slam_max_translation_delta_m <= 0.0f) {
                if (error) *error = "invalid --pnp-slam-max-translation";
                return false;
            }
        } else if (argument == "--pnp-slam-max-rotation") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->pnp_slam_max_rotation_delta_deg) ||
                options->pnp_slam_max_rotation_delta_deg <= 0.0f ||
                options->pnp_slam_max_rotation_delta_deg > 180.0f) {
                if (error) *error = "invalid --pnp-slam-max-rotation";
                return false;
            }
        } else if (argument == "--anchor-window-size") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value, &options->anchor_window_size) ||
                options->anchor_window_size == 0) {
                if (error) *error = "invalid --anchor-window-size";
                return false;
            }
        } else if (argument == "--anchor-minimum-anchors") {
            if (!NeedValue(&value) ||
                !ParseIntArgument(value, &integer) || integer < 1) {
                if (error) *error = "invalid --anchor-minimum-anchors";
                return false;
            }
            options->anchor_minimum_anchors = integer;
        } else if (argument == "--anchor-stable-updates") {
            if (!NeedValue(&value) ||
                !ParseIntArgument(value, &integer) || integer < 1) {
                if (error) *error = "invalid --anchor-stable-updates";
                return false;
            }
            options->anchor_stable_updates = integer;
        } else if (argument == "--anchor-max-translation-jump") {
            if (!NeedValue(&value)) return false;
            try { options->anchor_max_translation_jump_m = std::stof(value); }
            catch (...) { options->anchor_max_translation_jump_m = -1.0f; }
            if (!std::isfinite(options->anchor_max_translation_jump_m) ||
                options->anchor_max_translation_jump_m <= 0.0f) {
                if (error) *error = "invalid --anchor-max-translation-jump";
                return false;
            }
        } else if (argument == "--anchor-max-rotation-jump") {
            if (!NeedValue(&value)) return false;
            try { options->anchor_max_rotation_jump_deg = std::stof(value); }
            catch (...) { options->anchor_max_rotation_jump_deg = -1.0f; }
            if (!std::isfinite(options->anchor_max_rotation_jump_deg) ||
                options->anchor_max_rotation_jump_deg <= 0.0f) {
                if (error) *error = "invalid --anchor-max-rotation-jump";
                return false;
            }
        } else if (argument == "--anchor-max-translation-residual") {
            if (!NeedValue(&value)) return false;
            try {
                options->anchor_max_translation_residual_m = std::stof(value);
            } catch (...) {
                options->anchor_max_translation_residual_m = -1.0f;
            }
            if (!std::isfinite(options->anchor_max_translation_residual_m) ||
                options->anchor_max_translation_residual_m <= 0.0f) {
                if (error) {
                    *error = "invalid --anchor-max-translation-residual";
                }
                return false;
            }
        } else if (argument == "--anchor-max-rotation-residual") {
            if (!NeedValue(&value)) return false;
            try {
                options->anchor_max_rotation_residual_deg = std::stof(value);
            } catch (...) {
                options->anchor_max_rotation_residual_deg = -1.0f;
            }
            if (!std::isfinite(options->anchor_max_rotation_residual_deg) ||
                options->anchor_max_rotation_residual_deg <= 0.0f) {
                if (error) *error = "invalid --anchor-max-rotation-residual";
                return false;
            }
        } else if (argument == "--anchor-scale-window-size") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value, &options->anchor_scale_window_size) ||
                options->anchor_scale_window_size < 2) {
                if (error) *error = "invalid --anchor-scale-window-size";
                return false;
            }
        } else if (argument == "--anchor-scale-minimum-pairs") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value, &options->anchor_scale_minimum_pairs) ||
                options->anchor_scale_minimum_pairs == 0) {
                if (error) *error = "invalid --anchor-scale-minimum-pairs";
                return false;
            }
        } else if (argument == "--anchor-scale-minimum-baseline") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->anchor_scale_minimum_baseline_m) ||
                options->anchor_scale_minimum_baseline_m <= 0.0f) {
                if (error) {
                    *error = "invalid --anchor-scale-minimum-baseline";
                }
                return false;
            }
        } else if (argument == "--anchor-minimum-scale") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value, &options->anchor_minimum_scale) ||
                options->anchor_minimum_scale <= 0.0f) {
                if (error) *error = "invalid --anchor-minimum-scale";
                return false;
            }
        } else if (argument == "--anchor-maximum-scale") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value, &options->anchor_maximum_scale) ||
                options->anchor_maximum_scale <= 0.0f) {
                if (error) *error = "invalid --anchor-maximum-scale";
                return false;
            }
        } else if (argument == "--anchor-maximum-scale-mad") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->anchor_maximum_scale_mad) ||
                options->anchor_maximum_scale_mad <= 0.0f) {
                if (error) *error = "invalid --anchor-maximum-scale-mad";
                return false;
            }
        } else if (argument == "--anchor-maximum-similarity-rmse") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->anchor_maximum_similarity_rmse_m) ||
                options->anchor_maximum_similarity_rmse_m <= 0.0f) {
                if (error) {
                    *error = "invalid --anchor-maximum-similarity-rmse";
                }
                return false;
            }
        } else if (argument == "--anchor-reanchor-rejections") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --anchor-reanchor-rejections";
                return false;
            }
            options->anchor_reanchor_after_rejections = integer;
        } else if (argument == "--anchor-max-gap") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --anchor-max-gap";
                return false;
            }
            options->anchor_max_gap_frames = integer;
        } else if (argument == "--anchor-max-propagation-gap") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) {
                    *error = "invalid --anchor-max-propagation-gap";
                }
                return false;
            }
            options->anchor_max_propagation_gap_frames = integer;
        } else if (argument == "--slam-max-frame-translation-jump") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->slam_max_frame_translation_jump_m) ||
                options->slam_max_frame_translation_jump_m <= 0.0f) {
                if (error) {
                    *error = "invalid --slam-max-frame-translation-jump";
                }
                return false;
            }
        } else if (argument == "--slam-max-frame-rotation-jump") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->slam_max_frame_rotation_jump_deg) ||
                options->slam_max_frame_rotation_jump_deg <= 0.0f ||
                options->slam_max_frame_rotation_jump_deg > 180.0f) {
                if (error) {
                    *error = "invalid --slam-max-frame-rotation-jump";
                }
                return false;
            }
        } else if (argument == "--session-max-segment-frames") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --session-max-segment-frames";
                return false;
            }
            options->session_max_segment_frames = integer;
        } else if (argument == "--session-max-bridge-drift") {
            if (!NeedValue(&value)) return false;
            try { options->session_max_bridge_drift_m = std::stof(value); }
            catch (...) { options->session_max_bridge_drift_m = -1.0f; }
            if (!std::isfinite(options->session_max_bridge_drift_m) ||
                options->session_max_bridge_drift_m <= 0.0f) {
                if (error) *error = "invalid --session-max-bridge-drift";
                return false;
            }
        } else if (argument == "--session-max-bridge-rotation-drift") {
            if (!NeedValue(&value)) return false;
            try { options->session_max_bridge_drift_deg = std::stof(value); }
            catch (...) { options->session_max_bridge_drift_deg = -1.0f; }
            if (!std::isfinite(options->session_max_bridge_drift_deg) ||
                options->session_max_bridge_drift_deg <= 0.0f) {
                if (error) {
                    *error = "invalid --session-max-bridge-rotation-drift";
                }
                return false;
            }
        } else if (argument == "--session-local-anchor-refinement") {
            options->session_local_anchor_refinement = true;
        } else if (argument == "--session-local-anchor-pose-graph") {
            options->session_local_anchor_refinement = true;
            options->session_local_anchor_pose_graph = true;
        } else if (argument == "--session-local-anchor-ab") {
            options->session_local_anchor_ab = true;
        } else if (argument == "--session-local-anchor-ab-output") {
            if (!NeedValue(&options->session_local_anchor_ab_output)) {
                return false;
            }
        } else if (argument == "--session-track-diagnostics") {
            if (!NeedValue(&options->session_track_diagnostics_prefix)) {
                return false;
            }
        } else if (argument == "--session-continuous-observations") {
            options->session_continuous_observations = true;
        } else if (argument == "--finalized-update-replay") {
            options->finalized_update_replay = true;
        } else if (argument == "--finalized-similarity-bridge") {
            options->finalized_update_replay = true;
            options->finalized_similarity_bridge = true;
        } else if (argument == "--finalized-similarity-ab-output") {
            if (!NeedValue(&options->finalized_similarity_ab_output)) {
                return false;
            }
            options->finalized_update_replay = true;
        } else if (argument == "--finalized-update-wait-ms") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 0) {
                if (error) *error = "invalid --finalized-update-wait-ms";
                return false;
            }
            options->finalized_update_wait_ms = integer;
        } else if (argument == "--deterministic-step") {
            options->deterministic_step = true;
        } else if (argument == "--deterministic-step-timeout-ms") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 0) {
                if (error) *error = "invalid --deterministic-step-timeout-ms";
                return false;
            }
            options->deterministic_step_timeout_ms = integer;
        } else if (argument == "--no-session-local-anchor-refinement") {
            options->session_local_anchor_refinement = false;
            options->session_local_anchor_pose_graph = false;
        } else if (argument == "--no-session-local-anchor-pose-graph") {
            options->session_local_anchor_pose_graph = false;
        } else if (argument == "--session-min-local-anchor-updates") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(
                    value, &options->session_min_local_anchor_updates) ||
                options->session_min_local_anchor_updates < 2) {
                if (error) {
                    *error = "invalid --session-min-local-anchor-updates";
                }
                return false;
            }
        } else if (argument == "--session-max-local-anchor-gap") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) {
                    *error = "invalid --session-max-local-anchor-gap";
                }
                return false;
            }
            options->session_max_local_anchor_gap_frames = integer;
        } else if (argument == "--session-local-anchor-smoothness") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->session_local_anchor_smoothness) ||
                options->session_local_anchor_smoothness < 0.0f) {
                if (error) {
                    *error = "invalid --session-local-anchor-smoothness";
                }
                return false;
            }
        } else if (argument == "--session-local-anchor-segment-prior") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->session_local_anchor_segment_prior) ||
                options->session_local_anchor_segment_prior < 0.0f) {
                if (error) {
                    *error = "invalid --session-local-anchor-segment-prior";
                }
                return false;
            }
        } else if (argument == "--session-local-anchor-huber-translation") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->session_local_anchor_huber_translation_m) ||
                options->session_local_anchor_huber_translation_m <= 0.0f) {
                if (error) {
                    *error =
                        "invalid --session-local-anchor-huber-translation";
                }
                return false;
            }
        } else if (argument == "--session-local-anchor-huber-rotation") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->session_local_anchor_huber_rotation_deg) ||
                options->session_local_anchor_huber_rotation_deg <= 0.0f) {
                if (error) {
                    *error =
                        "invalid --session-local-anchor-huber-rotation";
                }
                return false;
            }
        } else if (argument == "--session-max-local-anchor-correction") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->session_max_local_anchor_correction_m) ||
                options->session_max_local_anchor_correction_m <= 0.0f) {
                if (error) {
                    *error =
                        "invalid --session-max-local-anchor-correction";
                }
                return false;
            }
        } else if (argument ==
                   "--session-max-local-anchor-rotation-correction") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->session_max_local_anchor_correction_deg) ||
                options->session_max_local_anchor_correction_deg <= 0.0f) {
                if (error) {
                    *error = "invalid --session-max-local-anchor-rotation-"
                             "correction";
                }
                return false;
            }
        } else if (argument == "--no-sparse-voxel-audit") {
            options->sparse_voxel_audit = false;
        } else if (argument == "--relaxed-update-profile") {
            options->relaxed_update_profile = true;
        } else if (argument == "--sparse-voxel-size") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value, &options->sparse_voxel_size_m) ||
                options->sparse_voxel_size_m <= 0.0f) {
                if (error) *error = "invalid --sparse-voxel-size";
                return false;
            }
        } else if (argument == "--sparse-voxel-min-track-frames") {
            if (!NeedValue(&value) ||
                !ParseIntArgument(value, &integer) || integer < 2) {
                if (error) *error =
                    "invalid --sparse-voxel-min-track-frames";
                return false;
            }
            options->sparse_voxel_min_track_frames = integer;
        } else if (argument == "--sparse-voxel-max-track-rmse") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->sparse_voxel_max_track_rmse_m) ||
                options->sparse_voxel_max_track_rmse_m <= 0.0f) {
                if (error) *error =
                    "invalid --sparse-voxel-max-track-rmse";
                return false;
            }
        } else if (argument == "--sparse-voxel-max-descriptor-distance") {
            if (!NeedValue(&value) ||
                !ParseIntArgument(value, &integer) || integer < 0 ||
                integer > 256) {
                if (error) *error =
                    "invalid --sparse-voxel-max-descriptor-distance";
                return false;
            }
            options->sparse_voxel_max_descriptor_distance = integer;
        } else if (argument == "--sparse-voxel-max-uncertainty") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->sparse_voxel_max_uncertainty_m) ||
                options->sparse_voxel_max_uncertainty_m <= 0.0f) {
                if (error) *error =
                    "invalid --sparse-voxel-max-uncertainty";
                return false;
            }
        } else if (argument == "--sparse-voxel-min-baseline") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value, &options->sparse_voxel_min_baseline_m) ||
                options->sparse_voxel_min_baseline_m < 0.0f) {
                if (error) *error =
                    "invalid --sparse-voxel-min-baseline";
                return false;
            }
        } else if (argument == "--sparse-voxel-min-view-angle") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->sparse_voxel_min_view_angle_deg) ||
                options->sparse_voxel_min_view_angle_deg < 0.0f) {
                if (error) *error =
                    "invalid --sparse-voxel-min-view-angle";
                return false;
            }
        } else if (argument == "--sparse-voxel-overlap-radius") {
            if (!NeedValue(&value) ||
                !ParseIntArgument(value, &integer) || integer < 0) {
                if (error) *error =
                    "invalid --sparse-voxel-overlap-radius";
                return false;
            }
            options->sparse_voxel_overlap_radius = integer;
        } else if (argument == "--sparse-voxel-max-reference-distance") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->sparse_voxel_max_reference_distance_m) ||
                options->sparse_voxel_max_reference_distance_m <= 0.0f) {
                if (error) *error =
                    "invalid --sparse-voxel-max-reference-distance";
                return false;
            }
        } else if (argument == "--sparse-voxel-min-overlap-voxels") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value,
                                   &options->sparse_voxel_min_overlap_voxels)) {
                if (error) *error =
                    "invalid --sparse-voxel-min-overlap-voxels";
                return false;
            }
        } else if (argument == "--sparse-voxel-min-overlap-ratio") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(value,
                                    &options->sparse_voxel_min_overlap_ratio) ||
                options->sparse_voxel_min_overlap_ratio < 0.0f ||
                options->sparse_voxel_min_overlap_ratio > 1.0f) {
                if (error) *error =
                    "invalid --sparse-voxel-min-overlap-ratio";
                return false;
            }
        } else if (argument == "--sparse-voxel-segment-ab-output") {
            if (!NeedValue(&options->sparse_voxel_segment_ab_output)) {
                return false;
            }
        } else if (argument ==
                   "--sparse-voxel-segment-max-anchor-age") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 0) {
                if (error) {
                    *error = "invalid --sparse-voxel-segment-max-anchor-age";
                }
                return false;
            }
            options->sparse_voxel_segment_max_anchor_age_frames = integer;
        } else if (argument ==
                   "--sparse-voxel-segment-min-overlap-voxels") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(
                    value,
                    &options->sparse_voxel_segment_min_overlap_voxels)) {
                if (error) {
                    *error =
                        "invalid --sparse-voxel-segment-min-overlap-voxels";
                }
                return false;
            }
        } else if (argument ==
                   "--sparse-voxel-segment-min-overlap-ratio") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value,
                    &options->sparse_voxel_segment_min_overlap_ratio) ||
                options->sparse_voxel_segment_min_overlap_ratio < 0.0f ||
                options->sparse_voxel_segment_min_overlap_ratio > 1.0f) {
                if (error) {
                    *error =
                        "invalid --sparse-voxel-segment-min-overlap-ratio";
                }
                return false;
            }
        } else if (argument == "--no-global-retrieval") {
            options->global_retrieval = false;
        } else if (argument == "--no-projection-tracking") {
            options->projection_tracking = false;
        } else if (argument == "--projection-search-radius") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->projection_search_radius_px) ||
                options->projection_search_radius_px < 1.0f) {
                if (error) *error = "invalid --projection-search-radius";
                return false;
            }
        } else if (argument == "--projection-recovery-max-frames") {
            if (!NeedValue(&value) ||
                !ParseIntArgument(value, &integer) || integer < 0) {
                if (error) *error = "invalid --projection-recovery-max-frames";
                return false;
            }
            options->projection_recovery_max_frames = integer;
        } else if (argument == "--projection-recovery-radius-growth") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->projection_recovery_radius_growth) ||
                options->projection_recovery_radius_growth < 1.0f) {
                if (error) {
                    *error = "invalid --projection-recovery-radius-growth";
                }
                return false;
            }
        } else if (argument == "--projection-recovery-max-radius") {
            if (!NeedValue(&value) ||
                !ParseFloatArgument(
                    value, &options->projection_recovery_max_radius_px) ||
                options->projection_recovery_max_radius_px < 1.0f) {
                if (error) {
                    *error = "invalid --projection-recovery-max-radius";
                }
                return false;
            }
        } else if (argument == "--retrieval-top-k") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1 || integer > 32) {
                if (error) *error = "invalid --retrieval-top-k";
                return false;
            }
            options->retrieval_top_k = integer;
        } else if (argument == "--retrieval-max-candidates") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 4) {
                if (error) *error = "invalid --retrieval-max-candidates";
                return false;
            }
            options->retrieval_max_candidates = integer;
        } else if (argument == "--retrieval-min-candidates") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 4) {
                if (error) *error = "invalid --retrieval-min-candidates";
                return false;
            }
            options->retrieval_min_candidates = integer;
        } else if (argument == "--retrieval-max-hamming") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1 || integer > 256) {
                if (error) *error = "invalid --retrieval-max-hamming";
                return false;
            }
            options->retrieval_max_hamming = integer;
        } else if (argument == "--keyframe-index") {
            if (!NeedValue(&options->keyframe_index_path)) {
                if (error) *error = "invalid --keyframe-index";
                return false;
            }
            sawKeyframeIndexPath = true;
            options->keyframe_index = true;
        } else if (argument == "--no-keyframe-index") {
            sawNoKeyframeIndex = true;
            options->keyframe_index = false;
        } else if (argument == "--keyframe-max-keyframes") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value, &options->keyframe_max_keyframes) ||
                options->keyframe_max_keyframes == 0) {
                if (error) *error = "invalid --keyframe-max-keyframes";
                return false;
            }
        } else if (argument == "--keyframe-max-descriptors") {
            if (!NeedValue(&value) ||
                !ParseSizeArgument(value, &options->keyframe_max_descriptors) ||
                options->keyframe_max_descriptors == 0) {
                if (error) *error = "invalid --keyframe-max-descriptors";
                return false;
            }
        } else if (argument == "--keyframe-min-descriptors") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --keyframe-min-descriptors";
                return false;
            }
            options->keyframe_min_descriptors = integer;
        } else if (argument == "--keyframe-top-k") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1) {
                if (error) *error = "invalid --keyframe-top-k";
                return false;
            }
            options->keyframe_top_k = integer;
        } else if (argument == "--keyframe-route-supplement") {
            options->keyframe_route_supplement = true;
        } else if (argument == "--no-keyframe-route-supplement") {
            options->keyframe_route_supplement = false;
        } else if (argument == "--no-keyframe-coarse-index") {
            options->keyframe_coarse_index = false;
        } else if (argument == "--keyframe-coarse-neighbours") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 1 || integer > 256) {
                if (error) *error = "invalid --keyframe-coarse-neighbours";
                return false;
            }
            options->keyframe_coarse_search_neighbours = integer;
        } else if (argument == "--keyframe-coarse-query-descriptors") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 0 || integer > 20000) {
                if (error) {
                    *error = "invalid --keyframe-coarse-query-descriptors";
                }
                return false;
            }
            options->keyframe_coarse_max_query_descriptors = integer;
        } else if (argument == "--keyframe-coarse-max-candidates") {
            if (!NeedValue(&value) || !ParseIntArgument(value, &integer) ||
                integer < 4) {
                if (error) {
                    *error = "invalid --keyframe-coarse-max-candidates";
                }
                return false;
            }
            options->keyframe_coarse_max_candidates = integer;
        } else {
            if (error) *error = "unknown option: " + argument;
            return false;
        }
    }
    if (sawKeyframeIndexPath && sawNoKeyframeIndex) {
        if (error) {
            *error = "--keyframe-index and --no-keyframe-index cannot be "
                     "used together";
        }
        return false;
    }
    if (options->anchor_maximum_scale <= options->anchor_minimum_scale) {
        if (error) {
            *error = "--anchor-maximum-scale must exceed --anchor-minimum-scale";
        }
        return false;
    }
    if ((options->pnp_slam_max_translation_delta_m > 0.0f) !=
        (options->pnp_slam_max_rotation_delta_deg > 0.0f)) {
        if (error) {
            *error = "--pnp-slam-max-translation and "
                     "--pnp-slam-max-rotation must be used together";
        }
        return false;
    }
    if (options->gt_map_maximum_depth_m <=
        options->gt_map_minimum_depth_m) {
        if (error) {
            *error = "--gt-map-max-depth must exceed --gt-map-min-depth";
        }
        return false;
    }
    if (options->gt_map_maximum_reprojection_error_px <
        options->gt_map_maximum_reprojection_rmse_px) {
        if (error) {
            *error = "--gt-map-max-error must be at least --gt-map-max-rmse";
        }
        return false;
    }
    if (options->keyframe_max_descriptors <
        static_cast<std::size_t>(options->keyframe_min_descriptors)) {
        if (error) {
            *error = "--keyframe-max-descriptors must be at least "
                     "--keyframe-min-descriptors";
        }
        return false;
    }
    return true;
}

void PrintUsage() {
    std::cout <<
        "Usage:\n"
        "  visual_localization build <vocab> <settings> <reference_input> <feature_map> [options]\n"
        "  visual_localization build-gt <vocab> <settings> <reference_input> <feature_map> --gt-poses <file> [options]\n"
        "  visual_localization query <vocab> <settings> <feature_map> <query_input> <report.csv> [options]\n\n"
        "Options:\n"
        "  --rgbd <depth_input>       optional RGB-D input (images/video/directory)\n"
        "  --timestamps <file>        timestamps; required with --imu or frame-keyed build-gt GT\n"
        "  --imu <file>               optional IMU input (RGB-D or monocular)\n"
        "  --gt-poses <file>          build only: Sim(3), or fixed poses for build-gt\n"
        "  --gt-key <type>            GT first column: auto, frame, or timestamp (default auto)\n"
        "  --gt-report <file>         build Sim(3) calibration report path\n"
        "  --gt-map-report <file>     build-gt triangulation quality report\n"
        "  --atlas-output <path>      build: save complete ORB-SLAM Atlas (.osa)\n"
        "  --atlas-load <path>        query: load prior ORB-SLAM Atlas (.osa)\n"
        "  --gt-map-min-observations <N> build-gt inlier views per landmark (default 3)\n"
        "  --gt-map-min-parallax <deg> minimum ray angle (default 1.5)\n"
        "  --gt-map-max-rmse <px>     maximum inlier reprojection RMSE (default 2)\n"
        "  --gt-map-max-error <px>    per-observation error limit (default 4)\n"
        "  --gt-map-min-depth <m>     minimum accepted depth (default 0.1)\n"
        "  --gt-map-max-depth <m>     maximum accepted depth (default 80)\n"
        "  --gt-map-max-time-error <s> keyframe/GT time limit (default 0.02)\n"
        "  --slam-trajectory-output <csv> write finalized raw SLAM camera poses\n"
        "  --map-vio-history-output <csv> write optimized local odometry history (not map-aligned)\n"
        "  --closed-gap-trajectory-output <csv> write endpoint-corrected map trajectory\n"
        "  --exploration-submap-output <path> save the complete local exploration sidecar\n"
        "  --finalized-observations-output <csv> export observations rebuilt from final BA\n"
        "  --finalized-observation-update use final-BA observations for --update-output\n"
        "  --max-features <N>         build point cap / whole-scan query live-feature cap (default 100000)\n"
        "  --min-observations <N>     MapPoint observation floor (default 1)\n"
        "  --no-landmark-geometry-gate disable multi-view landmark filtering\n"
        "  --landmark-geometry-ab-output <path> export opposite gate from same SLAM map\n"
        "  --landmark-geometry-diagnostics <csv> write per-landmark gate diagnostics\n"
        "  --landmark-geometry-strict-output <path> export an experimental stricter gate\n"
        "  --landmark-geometry-strict-diagnostics <csv> write strict-gate diagnostics\n"
        "  --landmark-strict-distance-mad-multiplier <N> strict robust limit (default 2)\n"
        "  --landmark-strict-min-distance-ratio <N> strict ratio limit (default 8)\n"
        "  --landmark-min-parallax <deg> minimum triangulation angle\n"
        "  --landmark-min-distance-group-samples <N> samples per view\n"
        "  --landmark-distance-mad-multiplier <N> robust log-distance limit\n"
        "  --landmark-min-distance-ratio <N> conservative distance limit\n"
        "  --min-inliers <N>          prior-pose acceptance floor (default 20)\n"
        "  --failures-to-fallback <N> consecutive failures before SLAM fallback\n"
        "  --successes-to-recover <N> consecutive prior successes to recover\n"
        "  --no-depth-gate            disable optional RGB-D pose consistency gate\n"
        "  --update-output <path>     choose the updated .vmap path (default: beside the report)\n"
        "  --no-map-update            skip this query's persistent-map update\n"
        "  --min-update-confirmations <N> independent fallback observations\n"
        "  --min-update-frame-gap <N> minimum frame gap between observations\n"
        "  --max-update-spread <m>    maximum candidate 3-D spread\n"
        "  --max-update-descriptor-distance <N> Hamming threshold for candidates\n"
        "  --max-pending-update-clusters <N> pending candidate capacity\n\n"
        "  --max-update-observations <N> total fallback observations retained\n"
        "  --lifecycle-failures-to-uncertain <N> visible misses before uncertain\n"
        "  --lifecycle-failures-to-obsolete <N> visible misses before obsolete\n"
        "  --lifecycle-successes-to-reactivate <N> matches before reactivation\n"
        "  --lifecycle-min-failure-frame-gap <N> independent miss spacing\n"
        "  --lifecycle-keypoint-radius <px> nearby-keypoint visibility radius\n"
        "  --lifecycle-no-keypoint-gate allow projection-only visibility evidence\n"
        "  --lifecycle-max-descriptor-distance <N> local descriptor visibility gate\n"
        "  --lifecycle-occlusion-tolerance <m> depth occlusion margin\n"
        "  --lifecycle-viewpoint-gate require a compatible historical view for misses\n"
        "  --lifecycle-max-viewpoint-angle <deg> candidate miss angle (default 60)\n"
        "  --lifecycle-viewpoint-ab-output <path> write opposite-policy shadow map\n"
        "  --no-lifecycle-updates     freeze in-memory feature lifecycle during query\n"
        "  --localization-ab-map <label=path> add a passive prior-map A/B arm\n"
        "  --localization-ab-report <csv> write long-form control/arm results\n"
        "  --reference-first-localization try an append-only fallback map after reference failure\n"
        "  --localization-fallback-map <label=path> active cascade fallback map\n"
        "  --reference-first-update-output <path> update the loaded fallback descendant\n"
        "  --pnp-match-report <csv>   write PnP matches and <csv>.poses.csv covariance\n"
        "  --no-publish-optimized-pose use raw PnP pose (default)\n"
        "  --publish-optimized-pose    publish tracker-refined pose (experimental)\n"
        "  --pnp-window-size <N>      experimental PnP/VIO pose window (0 disables)\n"
        "  --pnp-window-max-residual <m> maximum camera-centre correction\n"
        "  --pnp-window-max-rotation <deg> maximum rotation correction\n"
        "  --pnp-slam-max-translation <m> reject inconsistent PnP corrections\n"
        "  --pnp-slam-max-rotation <deg> paired rotation consistency limit\n"
        "  --anchor-window-size <N>  local-to-map bridge anchor window\n"
        "  --anchor-minimum-anchors <N> anchors required before bridge use\n"
        "  --anchor-stable-updates <N> consistent estimates before bridge use\n"
        "  --anchor-max-translation-jump <m> reject an abrupt bridge shift\n"
        "  --anchor-max-rotation-jump <deg> reject an abrupt bridge rotation\n"
        "  --anchor-max-translation-residual <m> window consistency limit\n"
        "  --anchor-max-rotation-residual <deg> window consistency limit\n"
        "  --anchor-scale-window-size <N> longer camera-centre scale window\n"
        "  --anchor-scale-minimum-pairs <N> baseline pairs required for scale\n"
        "  --anchor-scale-minimum-baseline <m> metric motion needed for scale\n"
        "  --anchor-minimum-scale <s> accepted local-to-prior scale floor\n"
        "  --anchor-maximum-scale <s> accepted local-to-prior scale ceiling\n"
        "  --anchor-maximum-scale-mad <s> maximum robust scale dispersion\n"
        "  --anchor-maximum-similarity-rmse <m> finalized Sim(3) fit limit\n"
        "  --anchor-reanchor-rejections <N> repeated jumps before new generation\n"
        "  --anchor-max-gap <N> frames without anchors before degradation\n\n"
        "  --anchor-max-propagation-gap <N> bounded SLAM-only global-pose frames (default 90)\n\n"
        "  --slam-max-frame-translation-jump <m> reset bridge on a local-pose jump (default 0.50)\n"
        "  --slam-max-frame-rotation-jump <deg> reset bridge on a local-pose jump (default 15)\n\n"
        "  --session-max-segment-frames <N> delayed submap segment length\n"
        "  --session-max-bridge-drift <m> split delayed submap on translation\n"
        "  --session-max-bridge-rotation-drift <deg> split on rotation\n"
        "  --session-local-anchor-refinement enable local bridge interpolation\n"
        "  --session-local-anchor-pose-graph smooth and bound anchor controls\n"
        "  --session-local-anchor-ab evaluate both policies on one SLAM run\n"
        "  --session-local-anchor-ab-output <path> write the shadow-policy .vmap\n"
        "  --session-track-diagnostics <prefix> write paired track centroids\n"
        "  --session-continuous-observations collect whenever bridge is stable\n"
        "  --finalized-update-replay rebuild update from final BA coordinates\n"
        "  --finalized-similarity-bridge apply fitted scale during final replay\n"
        "  --finalized-similarity-ab-output <path> compare SE(3) and Sim(3) final replays\n"
        "  --finalized-update-wait-ms <ms> LocalMapping drain timeout (default 5000)\n"
        "  --deterministic-step       wait for LocalMapping and LoopClosing after every query frame\n"
        "  --deterministic-step-timeout-ms <ms> per-frame backend wait budget (default 5000)\n"
        "  --no-session-local-anchor-refinement use one transform per segment\n"
        "  --no-session-local-anchor-pose-graph keep interpolation without graph smoothing\n"
        "  --session-min-local-anchor-updates <N> controls required for refinement\n"
        "  --session-max-local-anchor-gap <N> largest interpolated frame gap\n"
        "  --session-local-anchor-smoothness <w> adjacent-node graph weight\n"
        "  --session-local-anchor-segment-prior <w> conservative segment prior\n"
        "  --session-local-anchor-huber-translation <m> robust translation delta\n"
        "  --session-local-anchor-huber-rotation <deg> robust rotation delta\n"
        "  --session-max-local-anchor-correction <m> bounded local correction\n"
        "  --session-max-local-anchor-rotation-correction <deg> rotation bound\n\n"
        "  --no-sparse-voxel-audit  disable positive-only RGB voxel audit\n"
        "  --relaxed-update-profile  experimental sparse scan-end update gates\n"
        "  --sparse-voxel-size <m>  RGB evidence voxel size\n"
        "  --sparse-voxel-min-track-frames <N> frames per RGB track\n"
        "  --sparse-voxel-max-track-rmse <m> track position residual limit\n"
        "  --sparse-voxel-max-descriptor-distance <N> track Hamming limit\n"
        "  --sparse-voxel-max-uncertainty <m> bridge/position uncertainty limit\n"
        "  --sparse-voxel-min-baseline <m> minimum camera baseline\n"
        "  --sparse-voxel-min-view-angle <deg> minimum viewing-angle change\n"
        "  --sparse-voxel-overlap-radius <N> prior voxel-neighbour radius\n"
        "  --sparse-voxel-max-reference-distance <m> prior overlap distance\n"
        "  --sparse-voxel-min-overlap-voxels <N> prior overlap voxel floor\n"
        "  --sparse-voxel-min-overlap-ratio <0..1> prior overlap ratio floor\n"
        "  --sparse-voxel-segment-ab-output <path> write joint-gate shadow .vmap\n"
        "  --sparse-voxel-segment-max-anchor-age <N> shadow anchor age limit\n"
        "  --sparse-voxel-segment-min-overlap-voxels <N> shadow segment floor\n"
        "  --sparse-voxel-segment-min-overlap-ratio <0..1> shadow segment ratio\n\n"
        "  --no-global-retrieval   disable global candidate retrieval\n"
        "  --no-projection-tracking disable previous-pose projection matching\n"
        "  --projection-search-radius <px> local landmark search radius\n"
        "  --projection-recovery-max-frames <N> keep projection recovery alive\n"
        "  --projection-recovery-radius-growth <x> grow search radius per missed frame\n"
        "  --projection-recovery-max-radius <px> cap recovery search radius\n"
        "  --retrieval-top-k <N>  descriptor neighbours per query feature\n"
        "  --retrieval-max-candidates <N> maximum candidate landmarks\n"
        "  --retrieval-min-candidates <N> minimum votes before using retrieval\n"
        "  --retrieval-max-hamming <N> retrieval descriptor distance limit\n"
        "  --keyframe-index <path>  persistent keyframe retrieval sidecar\n"
        "  --no-keyframe-index      disable sidecar build/load\n"
        "  --keyframe-max-keyframes <N> keyframes retained in sidecar\n"
        "  --keyframe-max-descriptors <N> descriptors per keyframe\n"
        "  --keyframe-min-descriptors <N> minimum keyframe support\n"
        "  --keyframe-top-k <N>    keyframes used for each query proposal\n"
        "  --keyframe-route-supplement add a top-k/4 updated-route quota\n"
        "  --no-keyframe-route-supplement disable updated-route quota (default)\n"
        "  --no-keyframe-coarse-index disable runtime FLANN-LSH proposal\n"
        "  --keyframe-coarse-neighbours <N> LSH neighbours per query descriptor\n"
        "  --keyframe-coarse-query-descriptors <N> query descriptor cap (0=all)\n"
        "  --keyframe-coarse-max-candidates <N> candidate landmark cap\n\n"
        "Environment:\n"
        "  ROOM_MAPPING_START_FRAME / ROOM_MAPPING_END_FRAME select a frame range.\n"
        "  ROOM_MAPPING_RANDOM_SEED fixes DBoW2/OpenCV randomness for repeats.\n"
        "  ROOM_MAPPING_ROBOT_ID identifies this run's map-update contributor.\n"
        "  ROOM_MAPPING_PROJECTION_PROMOTION_* tune the projection-prior\n"
        "    quality gate (defaults: inliers=50, ratio=0.35, coverage=0.15,\n"
        "    grid=5, reprojection RMSE=2.2 px).\n"
        "  ROOM_MAPPING_GLOBAL_PRIOR_TEMPORAL_GATE opt-in temporal PnP check\n"
        "    (default=0; only active after Atlas installation).\n"
        "  ROOM_MAPPING_GLOBAL_PRIOR_TEMPORAL_MAX_TRANSLATION_M / ...ROTATION_DEG\n"
        "    temporal limits (defaults: 0.30 m / 8 deg).\n"
        "  ROOM_MAPPING_MAP_VIO_TRANSLATION_SIGMA_FLOOR_M and\n"
        "  ROOM_MAPPING_MAP_VIO_ROTATION_SIGMA_FLOOR_RAD tune relative-map\n"
        "    factor confidence (defaults: 0.05 m / 0.01745 rad).\n"
        "  ROOM_MAPPING_MAP_VIO_MAP_HUBER_DELTA tunes robust downweighting\n"
        "    for map-relative factors (default: 3.547).\n"
        "  ROOM_MAPPING_RELATIVE_ANCHOR_MIN_GAP / ...TRANSLATION_M /\n"
        "  ...ROTATION_DEG hold a local map-match anchor until a meaningful\n"
        "    baseline is available (defaults: 8 frames / 0.25 m / 8 deg).\n";
}

void ApplyConfiguredRandomSeed() {
    const char* value = std::getenv("ROOM_MAPPING_RANDOM_SEED");
    if (!value || value[0] == '\0') return;
    try {
        const unsigned long parsed = std::stoul(value);
        if (parsed > 0x7fffffffUL) {
            throw std::out_of_range("seed outside supported range");
        }
        // Seed both DBoW2's rand()-based RANSAC helpers and OpenCV before
        // constructing the SLAM system.  The default remains time-seeded
        // when the environment variable is absent.
        DUtils::Random::SeedRandOnce(static_cast<int>(parsed));
        cv::theRNG().state = static_cast<uint64_t>(parsed);
        std::cout << "[visual-localization] random_seed=" << parsed
                  << std::endl;
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "ROOM_MAPPING_RANDOM_SEED must be an integer in [0,2147483647]");
    }
}

int EnvironmentInt(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return fallback;
    try {
        return std::stoi(value);
    } catch (...) {
        return fallback;
    }
}

std::string EnvironmentString(const char* name, const std::string& fallback) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return fallback;
    return std::string(value);
}

float EnvironmentFloat(const char* name, float fallback) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return fallback;
    try {
        const float parsed = std::stof(value);
        return std::isfinite(parsed) ? parsed : fallback;
    } catch (...) {
        return fallback;
    }
}

// Projection-guided matching is useful for keeping a short visual track
// alive, but it is a weaker measurement than a fresh global localization.
// Do not promote a marginal projection result to an absolute map prior: the
// next SLAM frame would otherwise be forced to inherit a bad correction.  The
// thresholds are intentionally kept at the application boundary so global
// LocalizePrepared() results are unaffected.  Environment overrides make the
// policy easy to tune without changing the serialized map or the PnP solver.
bool ProjectionPriorPassesPromotionGate(
    const ORB_SLAM3::VisualLocalizationResult& result,
    std::string* rejectionReason) {
    const int minimumInliers = std::max(
        4, EnvironmentInt("ROOM_MAPPING_PROJECTION_PROMOTION_MIN_INLIERS",
                          50));
    const float minimumInlierRatio = std::max(
        0.0f, std::min(1.0f, EnvironmentFloat(
            "ROOM_MAPPING_PROJECTION_PROMOTION_MIN_INLIER_RATIO", 0.35f)));
    const float minimumCoverage = std::max(
        0.0f, std::min(1.0f, EnvironmentFloat(
            "ROOM_MAPPING_PROJECTION_PROMOTION_MIN_COVERAGE", 0.15f)));
    const int minimumGridCells = std::max(
        1, EnvironmentInt("ROOM_MAPPING_PROJECTION_PROMOTION_MIN_GRID_CELLS",
                          5));
    const float maximumRmse = std::max(
        0.1f, EnvironmentFloat("ROOM_MAPPING_PROJECTION_PROMOTION_MAX_RMSE",
                                2.2f));

    std::vector<std::string> reasons;
    if (result.inliers < minimumInliers)
        reasons.push_back("projection_promotion_few_inliers");
    if (!std::isfinite(result.inlier_ratio) ||
        result.inlier_ratio < minimumInlierRatio)
        reasons.push_back("projection_promotion_low_inlier_ratio");
    if (!std::isfinite(result.spatial_coverage) ||
        result.spatial_coverage < minimumCoverage)
        reasons.push_back("projection_promotion_low_coverage");
    if (result.image_grid_cells < minimumGridCells)
        reasons.push_back("projection_promotion_low_grid_coverage");
    if (!std::isfinite(result.reprojection_rmse) ||
        result.reprojection_rmse > maximumRmse)
        reasons.push_back("projection_promotion_high_rmse");

    if (rejectionReason) {
        rejectionReason->clear();
        for (std::size_t index = 0; index < reasons.size(); ++index) {
            if (index > 0) rejectionReason->append(";");
            rejectionReason->append(reasons[index]);
        }
    }
    return reasons.empty();
}

// A global localization result is an absolute measurement that can overwrite
// the live SLAM state.  Keep this application-level safety gate separate from
// VisualLocalizer's ordinary acceptance result: callers still get the raw PnP
// diagnostics, but a geometrically weak result is not queued as a tracker
// prior and cannot become an anchor or an update observation.
ORB_SLAM3::VisualLocalizationConfig GlobalPriorQualityPolicy() {
    ORB_SLAM3::VisualLocalizationConfig policy;
    policy.enforce_global_prior_quality = true;
    policy.global_prior_minimum_inliers = std::max(
        4, EnvironmentInt("ROOM_MAPPING_GLOBAL_PRIOR_MIN_INLIERS", 20));
    policy.global_prior_minimum_inlier_ratio = std::max(
        0.0f, std::min(1.0f, EnvironmentFloat(
            "ROOM_MAPPING_GLOBAL_PRIOR_MIN_INLIER_RATIO", 0.45f)));
    policy.global_prior_minimum_coverage = std::max(
        0.0f, std::min(1.0f, EnvironmentFloat(
            "ROOM_MAPPING_GLOBAL_PRIOR_MIN_COVERAGE", 0.12f)));
    policy.global_prior_minimum_grid_cells = std::max(
        1, EnvironmentInt("ROOM_MAPPING_GLOBAL_PRIOR_MIN_GRID_CELLS", 4));
    policy.global_prior_maximum_rmse_px = std::max(
        0.1f, EnvironmentFloat("ROOM_MAPPING_GLOBAL_PRIOR_MAX_RMSE", 2.2f));

    return policy;
}

bool GlobalPriorPassesQualityGate(
    const ORB_SLAM3::VisualLocalizationResult& result,
    std::string* rejectionReason) {
    return ORB_SLAM3::GlobalPriorPassesQualityPolicy(
        result, GlobalPriorQualityPolicy(), rejectionReason);
}

// Repeated texture can produce a geometrically convincing PnP solution at a
// different place in the map.  During an already established, frame-to-frame
// track we have a motion prediction from the previous accepted map pose.  Use
// it as a second, temporal check.  A first result after a gap is deliberately
// left to the normal relocalization gates; rejecting that first result would
// prevent recovery when the robot really re-enters the mapped area.
bool GlobalPriorPassesTemporalGate(
    const ORB_SLAM3::VisualLocalizationResult& result,
    bool predictionValid,
    bool consecutiveFrame,
    const Sophus::SE3f& predictedCameraFromMap,
    std::string* rejectionReason) {
    if (rejectionReason) rejectionReason->clear();
    // A local SLAM motion increment is only comparable with a prior-map pose
    // after the local and persistent frames have been related. During the
    // initial warming period the two frames may differ by arbitrary rotation
    // and scale, so this check is opt-in until that relation is established.
    if (!EnvironmentInt("ROOM_MAPPING_GLOBAL_PRIOR_TEMPORAL_GATE", 0) ||
        !predictionValid || !consecutiveFrame ||
        !result.T_camera_map.matrix().allFinite() ||
        !predictedCameraFromMap.matrix().allFinite()) {
        return true;
    }

    const float maximumTranslation = std::max(
        0.01f, EnvironmentFloat(
            "ROOM_MAPPING_GLOBAL_PRIOR_TEMPORAL_MAX_TRANSLATION_M", 0.30f));
    const float maximumRotationDegrees = std::max(
        0.1f, EnvironmentFloat(
            "ROOM_MAPPING_GLOBAL_PRIOR_TEMPORAL_MAX_ROTATION_DEG", 8.0f));
    const Eigen::Vector3f resultCenter =
        result.T_camera_map.inverse().translation();
    const Eigen::Vector3f predictedCenter =
        predictedCameraFromMap.inverse().translation();
    const float translationDelta =
        (resultCenter - predictedCenter).norm();
    const Sophus::SO3f relativeRotation =
        predictedCameraFromMap.inverse().so3() *
        result.T_camera_map.inverse().so3();
    const float rotationDeltaDegrees =
        relativeRotation.log().norm() * 57.29577951308232f;
    if (!std::isfinite(translationDelta) ||
        !std::isfinite(rotationDeltaDegrees) ||
        translationDelta > maximumTranslation ||
        rotationDeltaDegrees > maximumRotationDegrees) {
        if (rejectionReason) {
            std::ostringstream reason;
            reason << "global_prior_temporal_inconsistent";
            *rejectionReason = reason.str();
        }
        return false;
    }
    return true;
}

bool IsUsableRgb(const cv::Mat& image) {
    return !image.empty() && image.rows > 0 && image.cols > 0 &&
           image.depth() == CV_8U &&
           (image.channels() == 1 || image.channels() == 3 ||
            image.channels() == 4);
}

bool IsUsableDepth(const cv::Mat& depth, const cv::Size& rgbSize) {
    if (depth.empty() || depth.size() != rgbSize || depth.channels() != 1) {
        return false;
    }
    if (depth.type() != CV_8UC1 && depth.type() != CV_16UC1 &&
        depth.type() != CV_32FC1) {
        return false;
    }
    if (depth.type() == CV_32FC1) {
        cv::Mat positive = depth > 0.0f;
        return cv::countNonZero(positive) > 0;
    }
    return cv::countNonZero(depth) > 0;
}

bool PrepareInputTimestamps(const std::string& path,
                            const FrameInput& input,
                            std::vector<double>* timestamps,
                            std::string* error) {
    return LoadFrameTimestamps(path, input, timestamps, error);
}

bool CameraDifference(const ORB_SLAM3::VisualCameraModel& left,
                      const ORB_SLAM3::VisualCameraModel& right) {
    const float scale = std::max(1.0f, std::max(
        std::max(std::abs(left.fx), std::abs(left.fy)),
        std::max(std::abs(right.fx), std::abs(right.fy))));
    return left.width != right.width || left.height != right.height ||
           std::abs(left.fx - right.fx) > 0.01f * scale ||
           std::abs(left.fy - right.fy) > 0.01f * scale ||
           std::abs(left.cx - right.cx) > 0.01f * scale ||
           std::abs(left.cy - right.cy) > 0.01f * scale;
}

ORB_SLAM3::GlobalAnchorConfig MakeGlobalAnchorConfig(
    const CommandOptions& options) {
    ORB_SLAM3::GlobalAnchorConfig config;
    config.window_size = options.anchor_window_size;
    config.minimum_anchors = options.anchor_minimum_anchors;
    config.stable_updates = options.anchor_stable_updates;
    config.minimum_inliers = options.minimum_inliers;
    config.maximum_translation_jump_m =
        options.anchor_max_translation_jump_m;
    config.maximum_rotation_jump_deg = options.anchor_max_rotation_jump_deg;
    config.maximum_translation_residual_m =
        options.anchor_max_translation_residual_m;
    config.maximum_rotation_residual_deg =
        options.anchor_max_rotation_residual_deg;
    config.scale_window_size = options.anchor_scale_window_size;
    config.minimum_scale_pairs = options.anchor_scale_minimum_pairs;
    config.minimum_scale_baseline_m =
        options.anchor_scale_minimum_baseline_m;
    config.minimum_scale = options.anchor_minimum_scale;
    config.maximum_scale = options.anchor_maximum_scale;
    config.maximum_scale_mad = options.anchor_maximum_scale_mad;
    // A full similarity fit supplies the rotation, translation, and scale as
    // one coherent transform. The pairwise scale estimate remains available
    // in diagnostics, but must not validate a transform whose global fit is
    // poor.
    config.use_similarity_scale_fit = true;
    config.maximum_similarity_rmse_m =
        options.anchor_maximum_similarity_rmse_m;
    config.reanchor_after_rejections =
        options.anchor_reanchor_after_rejections;
    config.maximum_anchor_gap_frames = options.anchor_max_gap_frames;
    config.maximum_propagation_gap_frames =
        options.anchor_max_propagation_gap_frames;
    return config;
}

ORB_SLAM3::VisualLandmarkGeometryConfig MakeLandmarkGeometryConfig(
    const CommandOptions& options) {
    ORB_SLAM3::VisualLandmarkGeometryConfig config;
    config.enabled = options.landmark_geometry_gate;
    config.minimum_keyframe_observations = 2;
    config.minimum_parallax_deg =
        options.landmark_minimum_parallax_deg;
    config.minimum_distance_group_samples =
        options.landmark_minimum_distance_group_samples;
    config.distance_log_mad_multiplier =
        options.landmark_distance_log_mad_multiplier;
    config.minimum_distance_outlier_ratio =
        options.landmark_minimum_distance_outlier_ratio;
    return config;
}

ORB_SLAM3::VisualLandmarkGeometryConfig MakeStrictLandmarkGeometryConfig(
    const CommandOptions& options) {
    ORB_SLAM3::VisualLandmarkGeometryConfig config =
        MakeLandmarkGeometryConfig(options);
    config.enabled = true;
    config.distance_log_mad_multiplier =
        options.landmark_strict_distance_log_mad_multiplier;
    config.minimum_distance_outlier_ratio =
        options.landmark_strict_minimum_distance_outlier_ratio;
    return config;
}

void AccumulateLandmarkGeometryReport(
    const ORB_SLAM3::VisualLandmarkGeometryReport& source,
    ORB_SLAM3::VisualLandmarkGeometryReport* destination) {
    if (!destination) return;
    destination->input_landmarks += source.input_landmarks;
    destination->non_null_landmarks += source.non_null_landmarks;
    destination->null_landmark_slots += source.null_landmark_slots;
    destination->accepted_landmarks += source.accepted_landmarks;
    destination->rejected_invalid_landmark +=
        source.rejected_invalid_landmark;
    destination->rejected_nonfinite_position +=
        source.rejected_nonfinite_position;
    destination->rejected_insufficient_observations +=
        source.rejected_insufficient_observations;
    destination->rejected_insufficient_parallax +=
        source.rejected_insufficient_parallax;
    destination->rejected_distance_outlier +=
        source.rejected_distance_outlier;
    destination->distance_groups_evaluated +=
        source.distance_groups_evaluated;
    destination->distance_observations_rejected +=
        source.distance_observations_rejected;
    destination->distance_distribution_landmarks +=
        source.distance_distribution_landmarks;
}

void PrintLandmarkGeometryReport(
    const char* role,
    bool enabled,
    const ORB_SLAM3::VisualLandmarkGeometryReport& report) {
    std::cout << "[visual-localization] landmark geometry audit: role="
              << role << " enabled=" << (enabled ? 1 : 0)
              << " input=" << report.input_landmarks
              << " non_null=" << report.non_null_landmarks
              << " null_slots=" << report.null_landmark_slots
              << " accepted=" << report.accepted_landmarks
              << " rejected_invalid=" << report.rejected_invalid_landmark
              << " rejected_nonfinite="
              << report.rejected_nonfinite_position
              << " rejected_observations="
              << report.rejected_insufficient_observations
              << " rejected_parallax="
              << report.rejected_insufficient_parallax
              << " rejected_distance="
              << report.rejected_distance_outlier
              << " distance_groups=" << report.distance_groups_evaluated
              << " distance_observations_rejected="
              << report.distance_observations_rejected
              << " median_distance_map_units="
              << report.median_observation_distance
              << " log_distance_mad=" << report.log_distance_mad
              << " max_distance_map_units="
              << report.maximum_observation_distance << std::endl;
}

ORB_SLAM3::VisualKeyframeIndexConfig MakeKeyframeIndexConfig(
    const CommandOptions& options) {
    ORB_SLAM3::VisualKeyframeIndexConfig config;
    config.maximum_keyframes = options.keyframe_max_keyframes;
    config.allow_query_capacity_growth = true;
    config.merge_duplicate_query_views = true;
    config.maximum_query_keyframes = static_cast<std::size_t>(std::max(1,
        EnvironmentInt("ROOM_MAPPING_QUERY_MAX_KEYFRAMES", 20000)));
    config.maximum_descriptors_per_keyframe =
        options.keyframe_max_descriptors;
    config.minimum_descriptors_per_keyframe =
        options.keyframe_min_descriptors;
    config.top_keyframes = options.keyframe_top_k;
    config.supplement_route_records = options.keyframe_route_supplement;
    config.top_k_per_query = options.retrieval_top_k;
    config.maximum_hamming_distance = options.retrieval_max_hamming;
    config.maximum_candidates =
        static_cast<std::size_t>(options.retrieval_max_candidates);
    config.minimum_candidates = options.retrieval_min_candidates;
    return config;
}

bool WriteReferenceKeyframeIndex(
    ORB_SLAM3::Map* map,
    const ORB_SLAM3::VisualFeatureMap& featureMap,
    const SimilarityCalibration& similarity,
    const ORB_SLAM3::VisualKeyframeIndexConfig& config,
    const std::string& path,
    std::size_t* records,
    std::string* error) {
    ORB_SLAM3::VisualKeyframeIndex keyframeIndex;
    if (!ORB_SLAM3::VisualKeyframeIndex::FromMap(
            map, featureMap, config, &keyframeIndex, error)) {
        return false;
    }
    if (similarity.valid && !keyframeIndex.TransformPositions(
            similarity.scale, similarity.rotation, similarity.translation,
            error)) {
        return false;
    }
    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    if (!keyframeIndex.SaveAtomic(path, error)) return false;
    if (records) *records = keyframeIndex.Size();
    return true;
}

cv::Mat NormalizeGroundTruthDescriptor(const cv::Mat& descriptor) {
    if (descriptor.empty() || descriptor.type() != CV_8U ||
        descriptor.total() != 32) {
        return cv::Mat();
    }
    const cv::Mat normalized = descriptor.reshape(1, 1);
    return normalized.cols == 32 ? normalized.clone() : cv::Mat();
}

bool CollectGroundTruthLandmarkInputs(
    const std::vector<ORB_SLAM3::Map*>& maps,
    const std::vector<GroundTruthKeyframeMatch>& matches,
    ORB_SLAM3::GroundTruthPinholeCamera* camera,
    ORB_SLAM3::GroundTruthLandmarkInputVector* inputs,
    std::vector<GroundTruthLandmarkSource>* sources,
    GroundTruthObservationCollectionReport* report,
    std::string* error) {
    if (maps.empty() || !camera || !inputs || !sources || !report ||
        matches.empty()) {
        if (error) *error = "invalid ground-truth observation collection input";
        return false;
    }

    ORB_SLAM3::KeyFrame* calibrationKeyframe = matches.front().keyframe;
    if (!calibrationKeyframe || !std::isfinite(calibrationKeyframe->fx) ||
        !std::isfinite(calibrationKeyframe->fy) ||
        !std::isfinite(calibrationKeyframe->cx) ||
        !std::isfinite(calibrationKeyframe->cy) ||
        calibrationKeyframe->fx <= 0.0f || calibrationKeyframe->fy <= 0.0f) {
        if (error) *error = "matched keyframe has invalid pinhole intrinsics";
        return false;
    }
    camera->fx = calibrationKeyframe->fx;
    camera->fy = calibrationKeyframe->fy;
    camera->cx = calibrationKeyframe->cx;
    camera->cy = calibrationKeyframe->cy;

    std::unordered_map<ORB_SLAM3::KeyFrame*,
                       const GroundTruthKeyframeMatch*> matchByKeyframe;
    matchByKeyframe.reserve(matches.size());
    for (const GroundTruthKeyframeMatch& match : matches) {
        if (!match.keyframe || !match.pose) continue;
        const double tolerance = 1e-4;
        if (std::abs(match.keyframe->fx - camera->fx) > tolerance ||
            std::abs(match.keyframe->fy - camera->fy) > tolerance ||
            std::abs(match.keyframe->cx - camera->cx) > tolerance ||
            std::abs(match.keyframe->cy - camera->cy) > tolerance) {
            if (error) {
                *error = "matched keyframes do not share one pinhole camera model";
            }
            return false;
        }
        matchByKeyframe.emplace(match.keyframe, &match);
    }

    struct MapPointSource {
        ORB_SLAM3::Map* map = nullptr;
        ORB_SLAM3::MapPoint* map_point = nullptr;
        uint64_t map_id = 0;
        uint64_t map_point_id = 0;
    };
    std::vector<MapPointSource> mapPoints;
    for (ORB_SLAM3::Map* map : maps) {
        if (!map) continue;
        const std::vector<ORB_SLAM3::MapPoint*> points =
            map->GetAllMapPoints();
        for (ORB_SLAM3::MapPoint* mapPoint : points) {
            if (mapPoint && mapPoint->GetMap() != map) continue;
            MapPointSource source;
            source.map = map;
            source.map_point = mapPoint;
            source.map_id = static_cast<uint64_t>(map->GetId());
            source.map_point_id = mapPoint
                ? static_cast<uint64_t>(mapPoint->mnId) : 0;
            mapPoints.push_back(source);
        }
    }
    std::sort(mapPoints.begin(), mapPoints.end(),
              [](const MapPointSource& left, const MapPointSource& right) {
                  if (left.map_id != right.map_id) {
                      return left.map_id < right.map_id;
                  }
                  if (!left.map_point) return false;
                  if (!right.map_point) return true;
                  return left.map_point_id < right.map_point_id;
              });

    inputs->clear();
    sources->clear();
    *report = GroundTruthObservationCollectionReport();
    report->input_map_points = mapPoints.size();
    inputs->reserve(mapPoints.size());
    sources->reserve(mapPoints.size());
    for (const MapPointSource& mapPointSource : mapPoints) {
        ORB_SLAM3::MapPoint* mapPoint = mapPointSource.map_point;
        if (!mapPoint || mapPoint->isBad()) {
            ++report->bad_map_points;
            continue;
        }
        ORB_SLAM3::GroundTruthLandmarkInput input;
        input.map_point_id = mapPointSource.map_point_id;
        GroundTruthLandmarkSource source;
        source.map = mapPointSource.map;
        source.map_point = mapPoint;
        source.map_id = mapPointSource.map_id;
        source.map_point_id = mapPointSource.map_point_id;
        const std::map<ORB_SLAM3::KeyFrame*, std::tuple<int, int>> observations =
            mapPoint->GetObservations();
        std::vector<std::pair<ORB_SLAM3::KeyFrame*, int>> orderedObservations;
        orderedObservations.reserve(observations.size());
        for (const auto& item : observations) {
            orderedObservations.emplace_back(
                item.first, std::get<0>(item.second));
        }
        std::sort(orderedObservations.begin(), orderedObservations.end(),
                  [](const std::pair<ORB_SLAM3::KeyFrame*, int>& left,
                     const std::pair<ORB_SLAM3::KeyFrame*, int>& right) {
                      if (!left.first) return false;
                      if (!right.first) return true;
                      if (left.first->mTimeStamp != right.first->mTimeStamp) {
                          return left.first->mTimeStamp <
                                 right.first->mTimeStamp;
                      }
                      if (left.first->mnId != right.first->mnId) {
                          return left.first->mnId < right.first->mnId;
                      }
                      return left.second < right.second;
                  });
        for (const auto& item : orderedObservations) {
            ++report->input_observations;
            ORB_SLAM3::KeyFrame* keyframe = item.first;
            if (!keyframe || keyframe->isBad() ||
                keyframe->GetMap() != mapPointSource.map) {
                ++report->rejected_bad_keyframe;
                continue;
            }
            const auto found = matchByKeyframe.find(keyframe);
            if (found == matchByKeyframe.end() || !found->second->pose) {
                ++report->rejected_missing_ground_truth;
                continue;
            }
            const int keypointIndex = item.second;
            if (keypointIndex < 0 ||
                keypointIndex >= static_cast<int>(keyframe->mvKeysUn.size())) {
                ++report->rejected_invalid_keypoint;
                continue;
            }
            const cv::Point2f pixel = keyframe->mvKeysUn[
                static_cast<std::size_t>(keypointIndex)].pt;
            if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y)) {
                ++report->rejected_invalid_keypoint;
                continue;
            }

            ORB_SLAM3::GroundTruthFeatureObservation observation;
            observation.pixel = Eigen::Vector2d(pixel.x, pixel.y);
            observation.world_from_camera_rotation =
                GroundTruthWorldFromCameraRotation(*found->second->pose);
            observation.world_from_camera_translation =
                GroundTruthCameraCenter(*found->second->pose);
            // keyframe IDs are only diagnostic inside one landmark input;
            // include the Atlas map ID so records from separate maps cannot
            // alias if upstream IDs are ever reset.
            observation.keyframe_id =
                (mapPointSource.map_id * 0x9e3779b97f4a7c15ULL) ^
                static_cast<uint64_t>(keyframe->mnId);
            observation.timestamp = keyframe->mTimeStamp;
            input.observations.push_back(observation);
            source.observations.push_back(
                GroundTruthObservationSource{keyframe, keypointIndex});
            ++report->accepted_observations;
        }
        inputs->push_back(std::move(input));
        sources->push_back(std::move(source));
    }
    if (inputs->empty()) {
        if (error) *error = "reference map contains no usable MapPoints";
        return false;
    }
    if (error) error->clear();
    return true;
}

cv::Mat GroundTruthInlierDescriptor(
    const GroundTruthLandmarkSource& source,
    const ORB_SLAM3::GroundTruthLandmarkResult& result) {
    std::vector<cv::Mat> descriptors;
    descriptors.reserve(result.inlier_observation_indices.size());
    for (const std::size_t observationIndex :
         result.inlier_observation_indices) {
        if (observationIndex >= source.observations.size()) continue;
        const GroundTruthObservationSource& observation =
            source.observations[observationIndex];
        if (!observation.keyframe || observation.keyframe->isBad() ||
            observation.keypoint_index < 0 ||
            observation.keypoint_index >=
                observation.keyframe->mDescriptors.rows) {
            continue;
        }
        cv::Mat descriptor = NormalizeGroundTruthDescriptor(
            observation.keyframe->mDescriptors.row(
                observation.keypoint_index));
        if (!descriptor.empty()) descriptors.push_back(std::move(descriptor));
    }
    if (descriptors.empty()) return cv::Mat();

    int bestMedian = std::numeric_limits<int>::max();
    std::size_t bestIndex = 0;
    for (std::size_t left = 0; left < descriptors.size(); ++left) {
        std::vector<int> distances;
        distances.reserve(descriptors.size());
        for (std::size_t right = 0; right < descriptors.size(); ++right) {
            distances.push_back(static_cast<int>(std::lround(cv::norm(
                descriptors[left], descriptors[right], cv::NORM_HAMMING))));
        }
        std::sort(distances.begin(), distances.end());
        const int median = distances[(distances.size() - 1) / 2];
        if (median < bestMedian) {
            bestMedian = median;
            bestIndex = left;
        }
    }
    return descriptors[bestIndex].clone();
}

bool BuildGroundTruthKeyframeIndex(
    const ORB_SLAM3::VisualFeatureMap& featureMap,
    const std::vector<GroundTruthKeyframeMatch>& matches,
    const std::vector<GroundTruthLandmarkSource>& sources,
    const ORB_SLAM3::GroundTruthMapBuildResult& buildResult,
    const std::vector<GroundTruthExportCandidate,
                      Eigen::aligned_allocator<GroundTruthExportCandidate>>&
        candidates,
    const ORB_SLAM3::VisualKeyframeIndexConfig& requestedConfig,
    ORB_SLAM3::VisualKeyframeIndex* output,
    std::string* error) {
    if (!output || featureMap.Empty() || candidates.empty()) {
        if (error) *error = "null ground-truth keyframe index input";
        return false;
    }

    std::unordered_map<ORB_SLAM3::KeyFrame*, const GroundTruthPose*>
        poseByKeyframe;
    poseByKeyframe.reserve(matches.size());
    for (const GroundTruthKeyframeMatch& match : matches) {
        if (!match.keyframe || !match.pose) continue;
        poseByKeyframe.emplace(match.keyframe, match.pose);
    }

    std::unordered_map<ORB_SLAM3::KeyFrame*, std::set<uint32_t>>
        featuresByKeyframe;
    for (std::size_t featureIndex = 0;
         featureIndex < candidates.size(); ++featureIndex) {
        if (featureIndex > std::numeric_limits<uint32_t>::max()) {
            if (error) *error = "ground-truth feature index exceeds uint32 range";
            return false;
        }
        const std::size_t inputIndex = candidates[featureIndex].input_index;
        if (inputIndex >= sources.size() ||
            inputIndex >= buildResult.landmark_results.size()) {
            if (error) *error = "ground-truth index source is inconsistent";
            return false;
        }
        const GroundTruthLandmarkSource& source = sources[inputIndex];
        const ORB_SLAM3::GroundTruthLandmarkResult& landmark =
            buildResult.landmark_results[inputIndex];
        for (const std::size_t observationIndex :
             landmark.inlier_observation_indices) {
            if (observationIndex >= source.observations.size()) continue;
            ORB_SLAM3::KeyFrame* keyframe =
                source.observations[observationIndex].keyframe;
            if (!keyframe || keyframe->isBad() ||
                poseByKeyframe.find(keyframe) == poseByKeyframe.end()) {
                continue;
            }
            featuresByKeyframe[keyframe].insert(
                static_cast<uint32_t>(featureIndex));
        }
    }

    ORB_SLAM3::VisualKeyframeRecordVector records;
    records.reserve(featuresByKeyframe.size());
    const std::size_t maximumDescriptors = std::max<std::size_t>(
        1, requestedConfig.maximum_descriptors_per_keyframe);
    const std::size_t minimumDescriptors = static_cast<std::size_t>(
        std::max(1, requestedConfig.minimum_descriptors_per_keyframe));
    for (const auto& item : featuresByKeyframe) {
        ORB_SLAM3::KeyFrame* keyframe = item.first;
        const auto pose = poseByKeyframe.find(keyframe);
        if (!keyframe || pose == poseByKeyframe.end() || !pose->second ||
            item.second.size() < minimumDescriptors ||
            !std::isfinite(keyframe->mTimeStamp) ||
            keyframe->mTimeStamp < 0.0) {
            continue;
        }
        std::vector<uint32_t> indices(item.second.begin(), item.second.end());
        if (indices.size() > maximumDescriptors) {
            std::vector<uint32_t> sampled;
            sampled.reserve(maximumDescriptors);
            for (std::size_t index = 0; index < maximumDescriptors; ++index) {
                const std::size_t sourceIndex =
                    (index * indices.size()) / maximumDescriptors;
                sampled.push_back(indices[
                    std::min(sourceIndex, indices.size() - 1)]);
            }
            indices = std::move(sampled);
        }

        ORB_SLAM3::VisualKeyframeRecord record;
        record.keyframe_id = static_cast<uint64_t>(keyframe->mnId);
        record.timestamp = keyframe->mTimeStamp;
        record.camera_center =
            GroundTruthCameraCenter(*pose->second).cast<float>();
        record.descriptors = cv::Mat(
            static_cast<int>(indices.size()), 32, CV_8U);
        record.feature_indices = indices;
        bool valid = true;
        for (std::size_t row = 0; row < indices.size(); ++row) {
            const std::size_t featureIndex = indices[row];
            if (featureIndex >= featureMap.Size()) {
                valid = false;
                break;
            }
            const cv::Mat descriptor = NormalizeGroundTruthDescriptor(
                featureMap.Features()[featureIndex].descriptor);
            if (descriptor.empty()) {
                valid = false;
                break;
            }
            descriptor.copyTo(record.descriptors.row(static_cast<int>(row)));
        }
        if (!valid) continue;
        records.push_back(std::move(record));
    }
    std::sort(records.begin(), records.end(),
              [](const ORB_SLAM3::VisualKeyframeRecord& left,
                 const ORB_SLAM3::VisualKeyframeRecord& right) {
                  if (left.timestamp != right.timestamp) {
                      return left.timestamp < right.timestamp;
                  }
                  return left.keyframe_id < right.keyframe_id;
              });
    if (records.empty()) {
        if (error) {
            *error = "no ground-truth-matched keyframe has enough exported landmarks";
        }
        return false;
    }

    const std::size_t maximumRecords = std::max<std::size_t>(
        1, requestedConfig.maximum_keyframes);
    if (records.size() > maximumRecords) {
        ORB_SLAM3::VisualKeyframeRecordVector sampled;
        sampled.reserve(maximumRecords);
        for (std::size_t index = 0; index < maximumRecords; ++index) {
            const std::size_t sourceIndex =
                (index * records.size()) / maximumRecords;
            sampled.push_back(std::move(records[
                std::min(sourceIndex, records.size() - 1)]));
        }
        records = std::move(sampled);
    }

    return output->SetRecords(
        std::move(records), featureMap.Size(), error,
        featureMap.PrefixFingerprint(featureMap.Size()), featureMap.Size());
}

bool WriteGroundTruthMapReport(
    const std::string& path,
    bool indexBased,
    const GroundTruthKeyframeMatchReport& keyframeReport,
    const GroundTruthObservationCollectionReport& observationReport,
    const ORB_SLAM3::GroundTruthMapBuildResult& buildResult,
    const std::vector<GroundTruthLandmarkSource>& sources,
    const std::set<std::size_t>& exportedInputIndices,
    std::size_t rejectedMissingDescriptor,
    std::size_t rejectedFeatureCap,
    std::string* error) {
    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open ground-truth map report: " + path;
        return false;
    }
    stream << std::setprecision(12);
    stream << "# pose_key_type," << (indexBased ? "frame" : "timestamp")
           << "\n"
           << "# keyframes_total," << keyframeReport.total_keyframes << "\n"
           << "# keyframes_matched," << keyframeReport.matched_keyframes << "\n"
           << "# keyframes_invalid_timestamp,"
           << keyframeReport.rejected_invalid_timestamp << "\n"
           << "# keyframes_timestamp_mismatch,"
           << keyframeReport.rejected_timestamp_mismatch << "\n"
           << "# keyframes_missing_pose,"
           << keyframeReport.rejected_missing_pose << "\n"
           << "# maximum_keyframe_time_error_s,"
           << keyframeReport.maximum_time_error_s << "\n"
           << "# map_points_input," << observationReport.input_map_points
           << "\n"
           << "# map_points_bad," << observationReport.bad_map_points << "\n"
           << "# observations_input," << observationReport.input_observations
           << "\n"
           << "# observations_collected,"
           << observationReport.accepted_observations << "\n"
           << "# observations_bad_keyframe,"
           << observationReport.rejected_bad_keyframe << "\n"
           << "# observations_missing_ground_truth,"
           << observationReport.rejected_missing_ground_truth << "\n"
           << "# observations_invalid_keypoint,"
           << observationReport.rejected_invalid_keypoint << "\n"
           << "# landmarks_accepted," << buildResult.report.accepted_landmarks
           << "\n"
           << "# landmarks_rejected," << buildResult.report.rejected_landmarks
           << "\n"
           << "# rejected_invalid_input,"
           << buildResult.report.rejected_invalid_input << "\n"
           << "# rejected_insufficient_observations,"
           << buildResult.report.rejected_insufficient_observations << "\n"
           << "# rejected_insufficient_parallax,"
           << buildResult.report.rejected_insufficient_parallax << "\n"
           << "# rejected_ill_conditioned_geometry,"
           << buildResult.report.rejected_ill_conditioned_geometry << "\n"
           << "# rejected_insufficient_inliers,"
           << buildResult.report.rejected_insufficient_inliers << "\n"
           << "# rejected_optimization_failed,"
           << buildResult.report.rejected_optimization_failed << "\n"
           << "# rejected_depth_out_of_range,"
           << buildResult.report.rejected_depth_out_of_range << "\n"
           << "# rejected_distance_out_of_range,"
           << buildResult.report.rejected_distance_out_of_range << "\n"
           << "# rejected_reprojection_error,"
           << buildResult.report.rejected_reprojection_error << "\n"
           << "# landmarks_missing_descriptor," << rejectedMissingDescriptor
           << "\n"
           << "# landmarks_feature_cap," << rejectedFeatureCap << "\n"
           << "# features_exported," << exportedInputIndices.size() << "\n"
           << "# reprojection_rmse_mean_px,"
           << buildResult.report.mean_reprojection_rmse_px << "\n"
           << "# reprojection_rmse_p95_px,"
           << buildResult.report.p95_reprojection_rmse_px << "\n"
           << "# reprojection_rmse_max_px,"
           << buildResult.report.maximum_reprojection_rmse_px << "\n";
    stream << "map_id,map_point_id,accepted,exported,rejection,input_observations,"
              "valid_observations,inlier_observations,outlier_observations,"
              "pair_hypotheses,optimization_iterations,optimization_converged,"
              "maximum_parallax_deg,condition_number,initial_rmse_px,"
              "final_rmse_px,maximum_error_px,minimum_depth_m,maximum_depth_m,"
              "maximum_camera_distance_m,x_m,y_m,z_m\n";
    for (std::size_t index = 0;
         index < buildResult.landmark_results.size(); ++index) {
        const ORB_SLAM3::GroundTruthLandmarkResult& landmark =
            buildResult.landmark_results[index];
        const ORB_SLAM3::GroundTruthLandmarkDiagnostics& diagnostics =
            landmark.diagnostics;
        if (index >= sources.size()) {
            if (error) *error = "ground-truth report source list is inconsistent";
            return false;
        }
        stream << sources[index].map_id << ","
               << sources[index].map_point_id << ","
               << (diagnostics.accepted ? 1 : 0) << ","
               << (exportedInputIndices.count(index) != 0 ? 1 : 0) << ","
               << ORB_SLAM3::GroundTruthLandmarkRejectionName(
                      diagnostics.rejection)
               << "," << diagnostics.input_observations
               << "," << diagnostics.valid_observations
               << "," << diagnostics.inlier_observations
               << "," << diagnostics.outlier_observations
               << "," << diagnostics.pair_hypotheses_tested
               << "," << diagnostics.optimization_iterations
               << "," << (diagnostics.optimization_converged ? 1 : 0)
               << "," << diagnostics.maximum_parallax_deg
               << "," << diagnostics.linear_condition_number
               << "," << diagnostics.initial_reprojection_rmse_px
               << "," << diagnostics.final_reprojection_rmse_px
               << "," << diagnostics.maximum_reprojection_error_px
               << "," << diagnostics.minimum_depth_m
               << "," << diagnostics.maximum_depth_m
               << "," << diagnostics.maximum_camera_distance_m;
        if (diagnostics.accepted) {
            stream << "," << landmark.position.x()
                   << "," << landmark.position.y()
                   << "," << landmark.position.z();
        } else {
            stream << ",nan,nan,nan";
        }
        stream << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing ground-truth map report";
        return false;
    }
    if (error) error->clear();
    return true;
}

// Keep the complete ORB-SLAM observation graph when exporting an Atlas.  The
// lightweight .vmap is intentionally insufficient to recreate this graph,
// but build-gt still has the live KeyFrame/MapPoint objects.  Correct the
// objects in place while they are available, then serialize the real Atlas.
// Unaccepted landmarks are left untouched so this first export remains
// auditable; callers should treat it as a GT-corrected visual prior, not as a
// fully re-optimized inertial Atlas.
bool ApplyGroundTruthAtlasCorrection(
    const std::vector<ORB_SLAM3::Map*>& maps,
    const std::vector<GroundTruthKeyframeMatch>& matches,
    const std::vector<GroundTruthLandmarkSource>& sources,
    const ORB_SLAM3::GroundTruthMapBuildResult& buildResult,
    std::size_t* correctedKeyframes,
    std::size_t* correctedMapPoints,
    std::string* error) {
    if (maps.empty() || matches.empty() || sources.size() !=
            buildResult.landmark_results.size() ||
        buildResult.accepted_input_indices.size() !=
            buildResult.positions.size()) {
        if (error) *error = "invalid GT Atlas correction inputs";
        return false;
    }
    std::unordered_map<std::size_t, Eigen::Vector3f> positionByInput;
    positionByInput.reserve(buildResult.accepted_input_indices.size());
    for (std::size_t index = 0;
         index < buildResult.accepted_input_indices.size(); ++index) {
        const std::size_t inputIndex =
            buildResult.accepted_input_indices[index];
        if (inputIndex >= sources.size() ||
            inputIndex >= buildResult.landmark_results.size() ||
            !buildResult.landmark_results[inputIndex].diagnostics.accepted) {
            continue;
        }
        const Eigen::Vector3f position =
            buildResult.positions[index].cast<float>();
        if (!position.allFinite()) continue;
        positionByInput.emplace(inputIndex, position);
    }
    if (positionByInput.empty()) {
        if (error) *error = "GT Atlas correction has no accepted landmarks";
        return false;
    }

    std::size_t localKeyframes = 0;
    std::size_t localMapPoints = 0;
    for (ORB_SLAM3::Map* map : maps) {
        if (!map) continue;
        std::unique_lock<std::mutex> mapLock(map->mMutexMapUpdate);

        // Set all matched poses first.  KeyFrame::SetPose updates the
        // absolute pose but deliberately does not recompute mTcp; doing that
        // while walking the matches would leave parent links dependent on
        // match order.  Rebuild only links whose two endpoints were both
        // corrected below, preserving the original link for an unmatched
        // parent instead of mixing GT and SLAM poses silently.
        std::unordered_set<ORB_SLAM3::KeyFrame*> correctedKeyframes;

        for (const GroundTruthKeyframeMatch& match : matches) {
            ORB_SLAM3::KeyFrame* keyframe = match.keyframe;
            if (!keyframe || !match.pose || keyframe->isBad() ||
                keyframe->GetMap() != map) {
                continue;
            }
            const Eigen::Matrix3d worldFromCamera =
                GroundTruthWorldFromCameraRotation(*match.pose);
            const Eigen::Vector3d cameraCenter =
                GroundTruthCameraCenter(*match.pose);
            const Eigen::Matrix3f cameraFromWorldRotation =
                worldFromCamera.transpose().cast<float>();
            const Eigen::Vector3f cameraFromWorldTranslation =
                (-worldFromCamera.transpose() * cameraCenter).cast<float>();
            if (!cameraFromWorldRotation.allFinite() ||
                !cameraFromWorldTranslation.allFinite()) {
                continue;
            }
            keyframe->SetPose(Sophus::SE3f(
                cameraFromWorldRotation, cameraFromWorldTranslation));
            correctedKeyframes.insert(keyframe);
            ++localKeyframes;
        }

        std::size_t rebuiltParentLinks = 0;
        for (ORB_SLAM3::KeyFrame* keyframe : correctedKeyframes) {
            if (!keyframe || keyframe->isBad()) continue;
            ORB_SLAM3::KeyFrame* parent = keyframe->GetParent();
            if (parent && !parent->isBad() &&
                correctedKeyframes.count(parent) != 0) {
                keyframe->mTcp = keyframe->GetPose() *
                    parent->GetPoseInverse();
                ++rebuiltParentLinks;
            }
        }
        if (rebuiltParentLinks < correctedKeyframes.size()) {
            std::cout << "[visual-localization] GT Atlas correction: "
                      << "parent_links_rebuilt=" << rebuiltParentLinks
                      << "/" << correctedKeyframes.size()
                      << " (unmatched parent links retained)" << std::endl;
        }

        for (std::size_t inputIndex = 0; inputIndex < sources.size();
             ++inputIndex) {
            const auto position = positionByInput.find(inputIndex);
            if (position == positionByInput.end()) continue;
            const GroundTruthLandmarkSource& source = sources[inputIndex];
            ORB_SLAM3::MapPoint* mapPoint = source.map_point;
            if (!mapPoint || mapPoint->isBad() || source.map != map ||
                !position->second.allFinite()) {
                continue;
            }
            mapPoint->SetWorldPos(position->second);
            mapPoint->UpdateNormalAndDepth();
            ++localMapPoints;
        }

        // Rebuild covisibility weights after changing the KF poses and point
        // set.  The observation indices/descriptors themselves remain the
        // original ORB-SLAM data, so LoopClosing can use this Atlas natively.
        for (ORB_SLAM3::KeyFrame* keyframe : map->GetAllKeyFrames()) {
            if (keyframe && !keyframe->isBad() && keyframe->GetMap() == map)
                keyframe->UpdateConnections();
        }
    }
    if (correctedKeyframes) *correctedKeyframes = localKeyframes;
    if (correctedMapPoints) *correctedMapPoints = localMapPoints;
    if (error) error->clear();
    return localKeyframes > 0 && localMapPoints > 0;
}

bool ExportGroundTruthFeatureMap(
    const std::vector<ORB_SLAM3::Map*>& maps,
    const std::vector<GroundTruthPose>& poses,
    bool indexBased,
    const std::vector<double>& timestamps,
    const std::string& featureMapPath,
    const std::string& keyframeIndexPath,
    const RuntimeSettings& runtime,
    const CommandOptions& options,
    std::string* error) {
    std::vector<GroundTruthKeyframeMatch> matches;
    GroundTruthKeyframeMatchReport keyframeReport;
    if (!MatchKeyframesToGroundTruth(
            maps, poses, indexBased, timestamps,
            options.gt_map_maximum_time_error_s, &matches,
            &keyframeReport, error)) {
        return false;
    }
    std::cout << "[visual-localization] GT keyframe matching: matched="
              << keyframeReport.matched_keyframes << "/"
              << keyframeReport.total_keyframes
              << " timestamp_mismatch="
              << keyframeReport.rejected_timestamp_mismatch
              << " missing_pose=" << keyframeReport.rejected_missing_pose
              << " max_time_error_s="
              << keyframeReport.maximum_time_error_s << std::endl;

    ORB_SLAM3::GroundTruthPinholeCamera camera;
    ORB_SLAM3::GroundTruthLandmarkInputVector inputs;
    std::vector<GroundTruthLandmarkSource> sources;
    GroundTruthObservationCollectionReport observationReport;
    if (!CollectGroundTruthLandmarkInputs(
            maps, matches, &camera, &inputs, &sources,
            &observationReport, error)) {
        return false;
    }

    ORB_SLAM3::GroundTruthMapBuilderConfig builderConfig;
    builderConfig.minimum_observations = static_cast<std::size_t>(
        options.gt_map_minimum_observations);
    builderConfig.minimum_parallax_deg =
        options.gt_map_minimum_parallax_deg;
    builderConfig.minimum_depth_m = options.gt_map_minimum_depth_m;
    builderConfig.maximum_depth_m = options.gt_map_maximum_depth_m;
    builderConfig.maximum_camera_distance_m =
        options.gt_map_maximum_depth_m;
    builderConfig.maximum_reprojection_rmse_px =
        options.gt_map_maximum_reprojection_rmse_px;
    builderConfig.maximum_reprojection_error_px =
        options.gt_map_maximum_reprojection_error_px;
    ORB_SLAM3::GroundTruthMapBuilder builder(builderConfig);
    ORB_SLAM3::GroundTruthMapBuildResult buildResult;
    if (!builder.Build(camera, inputs, &buildResult, error)) return false;
    if (buildResult.positions.size() != buildResult.map_point_ids.size() ||
        buildResult.positions.size() !=
            buildResult.accepted_input_indices.size()) {
        if (error) {
            *error = "ground-truth builder returned inconsistent output sizes";
        }
        return false;
    }

    std::vector<GroundTruthExportCandidate,
                Eigen::aligned_allocator<GroundTruthExportCandidate>>
        candidates;
    candidates.reserve(buildResult.positions.size());
    std::size_t missingDescriptor = 0;
    for (std::size_t acceptedIndex = 0;
         acceptedIndex < buildResult.accepted_input_indices.size();
         ++acceptedIndex) {
        const std::size_t inputIndex =
            buildResult.accepted_input_indices[acceptedIndex];
        if (inputIndex >= sources.size() ||
            inputIndex >= buildResult.landmark_results.size() ||
            acceptedIndex >= buildResult.positions.size() ||
            acceptedIndex >= buildResult.map_point_ids.size()) {
            if (error) *error = "ground-truth builder returned inconsistent indices";
            return false;
        }
        cv::Mat descriptor = GroundTruthInlierDescriptor(
            sources[inputIndex], buildResult.landmark_results[inputIndex]);
        if (descriptor.empty()) {
            ++missingDescriptor;
            continue;
        }
        GroundTruthExportCandidate candidate;
        candidate.input_index = inputIndex;
        candidate.map_id = sources[inputIndex].map_id;
        candidate.map_point_id = buildResult.map_point_ids[acceptedIndex];
        candidate.observations = static_cast<uint32_t>(std::min<std::size_t>(
            buildResult.landmark_results[inputIndex]
                .diagnostics.inlier_observations,
            std::numeric_limits<uint32_t>::max()));
        candidate.position = buildResult.positions[acceptedIndex].cast<float>();
        candidate.descriptor = std::move(descriptor);
        candidates.push_back(std::move(candidate));
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const GroundTruthExportCandidate& left,
                 const GroundTruthExportCandidate& right) {
                  if (left.observations != right.observations) {
                      return left.observations > right.observations;
                  }
                  if (left.map_id != right.map_id) {
                      return left.map_id < right.map_id;
                  }
                  return left.map_point_id < right.map_point_id;
              });
    const std::size_t rejectedFeatureCap =
        candidates.size() > options.max_features
            ? candidates.size() - options.max_features : 0;
    if (candidates.size() > options.max_features) {
        candidates.resize(options.max_features);
    }

    ORB_SLAM3::VisualFeatureVector features;
    std::set<std::size_t> exportedInputIndices;
    features.reserve(candidates.size());
    for (GroundTruthExportCandidate& candidate : candidates) {
        ORB_SLAM3::VisualFeature feature;
        feature.position = candidate.position;
        feature.descriptor = std::move(candidate.descriptor);
        feature.observations = candidate.observations;
        feature.successful_matches = candidate.observations;
        feature.source_count = candidate.observations > 0 ? 1u : 0u;
        features.push_back(std::move(feature));
        exportedInputIndices.insert(candidate.input_index);
    }
    if (features.empty()) {
        if (error) {
            *error = "no ground-truth landmark passed triangulation and "
                     "descriptor checks";
        }
        return false;
    }
    ORB_SLAM3::VisualFeatureMap featureMap;
    if (!featureMap.SetFeatures(std::move(features), error)) {
        return false;
    }

    if (!options.atlas_output.empty()) {
        std::size_t correctedKeyframes = 0;
        std::size_t correctedMapPoints = 0;
        if (!ApplyGroundTruthAtlasCorrection(
                maps, matches, sources, buildResult, &correctedKeyframes,
                &correctedMapPoints, error)) {
            return false;
        }
        std::cout << "[visual-localization] GT Atlas correction: keyframes="
                  << correctedKeyframes << " map_points="
                  << correctedMapPoints
                  << " (unaccepted points retain their original SLAM state)"
                  << std::endl;
    }

    ORB_SLAM3::VisualKeyframeIndex keyframeIndex;
    if (options.keyframe_index) {
        if (!BuildGroundTruthKeyframeIndex(
                featureMap, matches, sources, buildResult, candidates,
                MakeKeyframeIndexConfig(options), &keyframeIndex, error)) {
            return false;
        }
    }

    const std::string reportPath = options.gt_map_report.empty()
        ? featureMapPath + ".gt-map.csv" : options.gt_map_report;
    const std::string stagedMapPath =
        GroundTruthTemporaryPath(featureMapPath, "map");
    const std::string stagedIndexPath = options.keyframe_index
        ? GroundTruthTemporaryPath(keyframeIndexPath, "index") : std::string();
    const std::string stagedReportPath =
        GroundTruthTemporaryPath(reportPath, "report");
    auto removeStaged = [&]() {
        if (fs::exists(stagedMapPath)) fs::remove(stagedMapPath);
        if (!stagedIndexPath.empty() && fs::exists(stagedIndexPath)) {
            fs::remove(stagedIndexPath);
        }
        if (fs::exists(stagedReportPath)) fs::remove(stagedReportPath);
    };
    for (const std::string& path : {featureMapPath, keyframeIndexPath,
                                    reportPath, stagedMapPath,
                                    stagedIndexPath, stagedReportPath}) {
        if (path.empty()) continue;
        const fs::path parent(path);
        if (!parent.parent_path().empty()) {
            fs::create_directories(parent.parent_path());
        }
    }
    if (!featureMap.SaveAtomic(stagedMapPath, runtime.camera, error)) {
        removeStaged();
        return false;
    }
    if (options.keyframe_index &&
        !keyframeIndex.SaveAtomic(stagedIndexPath, error)) {
        removeStaged();
        return false;
    }
    if (!WriteGroundTruthMapReport(
            stagedReportPath, indexBased, keyframeReport, observationReport,
            buildResult, sources, exportedInputIndices, missingDescriptor,
            rejectedFeatureCap, error)) {
        removeStaged();
        return false;
    }

    // Check the staged pair before touching the existing outputs. This
    // catches serialization or fingerprint errors while the old map remains
    // intact.
    ORB_SLAM3::VisualFeatureMap stagedMap;
    ORB_SLAM3::VisualCameraModel stagedCamera;
    if (!ORB_SLAM3::VisualFeatureMap::Load(
            stagedMapPath, &stagedMap, &stagedCamera, error)) {
        removeStaged();
        return false;
    }
    if (options.keyframe_index) {
        ORB_SLAM3::VisualKeyframeIndex stagedIndex;
        if (!ORB_SLAM3::VisualKeyframeIndex::Load(
                stagedIndexPath, &stagedIndex, error) ||
            !stagedIndex.CompatibleWithFeatureMap(stagedMap)) {
            if (error && error->empty()) {
                *error = "staged ground-truth keyframe index is incompatible "
                         "with the staged feature map";
            }
            removeStaged();
            return false;
        }
    }
    std::vector<GroundTruthArtifact> artifacts;
    artifacts.push_back(
        {featureMapPath, stagedMapPath, std::string(),
         GroundTruthArtifactRole::FEATURE_MAP});
    if (options.keyframe_index) {
        artifacts.push_back(
            {keyframeIndexPath, stagedIndexPath, std::string(),
             GroundTruthArtifactRole::KEYFRAME_INDEX});
    } else {
        // A previous sidecar must not survive a replacement made with
        // --no-keyframe-index, because it would be mistaken for the new map.
        artifacts.push_back(
            {keyframeIndexPath, std::string(), std::string(),
             GroundTruthArtifactRole::KEYFRAME_INDEX});
    }
    artifacts.push_back(
        {reportPath, stagedReportPath, std::string(),
         GroundTruthArtifactRole::REPORT});
    if (!CommitGroundTruthArtifacts(&artifacts, error)) {
        removeStaged();
        return false;
    }
    if (options.keyframe_index) {
        std::cout << "[visual-localization] GT keyframe index written: path="
                  << keyframeIndexPath << " records=" << keyframeIndex.Size()
                  << std::endl;
    }
    std::cout << "[visual-localization] GT feature map written: path="
              << featureMapPath << " features=" << featureMap.Size()
              << " triangulated=" << buildResult.report.accepted_landmarks
              << "/" << buildResult.report.input_landmarks
              << " report=" << reportPath << std::endl;
    return true;
}

bool ExportReferenceFeatureMap(
    ORB_SLAM3::Map* map,
    const std::string& featureMapPath,
    const std::string& keyframeIndexPath,
    const char* role,
    const RuntimeSettings& runtime,
    const CommandOptions& options,
    const SimilarityCalibration& similarity,
    const ORB_SLAM3::VisualLandmarkGeometryConfig& geometryConfig,
    ORB_SLAM3::VisualFeatureMap* featureMap,
    ORB_SLAM3::VisualLandmarkGeometryReport* geometryReport,
    std::string* error) {
    if (!ORB_SLAM3::VisualFeatureMap::FromMap(
            map, options.max_features, options.minimum_observations,
            geometryConfig, featureMap, geometryReport, error)) {
        return false;
    }
    PrintLandmarkGeometryReport(role, geometryConfig.enabled, *geometryReport);
    if (similarity.valid && !featureMap->TransformPositions(
            similarity.scale, similarity.rotation, similarity.translation,
            error)) {
        return false;
    }

    fs::path output(featureMapPath);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    if (!featureMap->SaveAtomic(featureMapPath, runtime.camera, error)) {
        return false;
    }

    if (options.keyframe_index) {
        std::size_t records = 0;
        std::string indexError;
        if (!WriteReferenceKeyframeIndex(
                map, *featureMap, similarity,
                MakeKeyframeIndexConfig(options), keyframeIndexPath,
                &records, &indexError)) {
            std::cerr << "[visual-localization] warning: " << role
                      << " keyframe index not written: " << indexError
                      << std::endl;
        } else {
            std::cout << "[visual-localization] keyframe index written: role="
                      << role << " path=" << keyframeIndexPath
                      << " records=" << records << std::endl;
        }
    }

    std::cout << "[visual-localization] feature map written: role=" << role
              << " path=" << featureMapPath
              << " geometry_gate=" << (geometryConfig.enabled ? 1 : 0)
              << " features=" << featureMap->Size() << std::endl;
    return true;
}

bool WriteLandmarkGeometryDiagnostics(
    const std::string& path,
    ORB_SLAM3::Map* map,
    const ORB_SLAM3::VisualLandmarkGeometryConfig& geometryConfig,
    const ORB_SLAM3::VisualFeatureMap& exportedMap,
    const SimilarityCalibration& similarity,
    std::string* error) {
    if (!map) {
        if (error) *error = "cannot write landmark diagnostics for a null map";
        return false;
    }
    const std::vector<ORB_SLAM3::MapPoint*> mapPoints =
        map->GetAllMapPoints();
    std::vector<ORB_SLAM3::VisualLandmarkGeometryDecision> decisions;
    if (!ORB_SLAM3::VisualFeatureMap::EvaluateMapPointGeometry(
            mapPoints, geometryConfig, &decisions, nullptr, error)) {
        return false;
    }

    std::unordered_set<uint64_t> exportedIds;
    exportedIds.reserve(exportedMap.TransientMapPointIds().size());
    for (const uint64_t id : exportedMap.TransientMapPointIds()) {
        exportedIds.insert(id);
    }

    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open landmark diagnostic output: " + path;
        return false;
    }
    stream << "map_point_id,is_bad,raw_x,raw_y,raw_z,output_x,output_y,"
              "output_z,sim3_applied,slam_observations,geometry_gate_enabled,"
              "geometry_accepted,exported,valid_keyframe_observations,"
              "distance_modeled_observations,distance_observations_rejected,"
              "maximum_distance_to_group_median_ratio,"
              "maximum_distance_to_group_limit_ratio,maximum_parallax_deg,"
              "median_observation_distance_map_units,"
              "geometry_rejection_reason\n";
    stream << std::setprecision(9);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (std::size_t index = 0; index < mapPoints.size(); ++index) {
        ORB_SLAM3::MapPoint* mapPoint = mapPoints[index];
        const bool bad = mapPoint && mapPoint->isBad();
        const uint64_t id = mapPoint
            ? static_cast<uint64_t>(mapPoint->mnId)
            : ORB_SLAM3::kInvalidVisualTrackId;
        Eigen::Vector3f rawPosition = Eigen::Vector3f::Constant(nan);
        if (mapPoint) rawPosition = mapPoint->GetWorldPos();
        Eigen::Vector3f outputPosition = rawPosition;
        if (similarity.valid && rawPosition.allFinite()) {
            outputPosition = similarity.scale *
                (similarity.rotation * rawPosition) + similarity.translation;
        }
        const int observations = mapPoint && !bad
            ? std::max(0, mapPoint->Observations()) : 0;
        ORB_SLAM3::VisualLandmarkGeometryDecision decision;
        if (index < decisions.size()) decision = decisions[index];
        const bool exported = mapPoint &&
            exportedIds.find(id) != exportedIds.end();
        stream << (mapPoint ? std::to_string(id) : "-1") << ","
               << (bad ? 1 : 0) << ","
               << rawPosition.x() << "," << rawPosition.y() << ","
               << rawPosition.z() << "," << outputPosition.x() << ","
               << outputPosition.y() << "," << outputPosition.z() << ","
               << (similarity.valid ? 1 : 0) << "," << observations << ","
               << (geometryConfig.enabled ? 1 : 0) << ","
               << (decision.accepted ? 1 : 0) << ","
               << (exported ? 1 : 0) << ","
               << decision.valid_keyframe_observations << ","
               << decision.distance_modeled_observations << ","
               << decision.distance_observations_rejected << ","
               << decision.maximum_distance_to_group_median_ratio << ","
               << decision.maximum_distance_to_group_limit_ratio << ","
               << decision.maximum_parallax_deg << ","
               << decision.median_observation_distance << ","
               << ORB_SLAM3::VisualLandmarkGeometryRejectionName(
                      decision.rejection)
               << "\n";
    }
    if (!stream.good()) {
        if (error) *error =
            "failed while writing landmark diagnostics: " + path;
        return false;
    }
    if (error) error->clear();
    return true;
}

ORB_SLAM3::SessionSubmapConfig MakeSessionSubmapConfig(
    const CommandOptions& options) {
    ORB_SLAM3::SessionSubmapConfig config;
    config.maximum_observations = options.maximum_update_observations;
    config.minimum_segment_observation_frames =
        std::max(2, options.minimum_update_confirmations);
    config.maximum_segment_frames = options.session_max_segment_frames;
    config.maximum_bridge_drift_m = options.session_max_bridge_drift_m;
    config.maximum_bridge_drift_deg = options.session_max_bridge_drift_deg;
    config.maximum_bridge_translation_rmse_m =
        options.anchor_max_translation_residual_m;
    config.maximum_bridge_rotation_rmse_deg =
        options.anchor_max_rotation_residual_deg;
    config.local_anchor_refinement =
        options.session_local_anchor_refinement;
    config.local_anchor_pose_graph =
        options.session_local_anchor_pose_graph;
    config.minimum_local_anchor_updates =
        options.session_min_local_anchor_updates;
    config.maximum_local_anchor_gap_frames =
        options.session_max_local_anchor_gap_frames;
    config.local_anchor_smoothness_weight =
        options.session_local_anchor_smoothness;
    config.local_anchor_segment_prior_weight =
        options.session_local_anchor_segment_prior;
    config.local_anchor_huber_translation_m =
        options.session_local_anchor_huber_translation_m;
    config.local_anchor_huber_rotation_deg =
        options.session_local_anchor_huber_rotation_deg;
    config.maximum_local_anchor_correction_m =
        options.session_max_local_anchor_correction_m;
    config.maximum_local_anchor_correction_deg =
        options.session_max_local_anchor_correction_deg;
    return config;
}

ORB_SLAM3::SparseRgbVoxelEvidenceConfig MakeSparseRgbVoxelConfig(
    const CommandOptions& options) {
    ORB_SLAM3::SparseRgbVoxelEvidenceConfig config;
    config.voxel_size_m = options.sparse_voxel_size_m;
    config.minimum_track_observation_frames =
        options.sparse_voxel_min_track_frames;
    config.maximum_track_position_rmse_m =
        options.sparse_voxel_max_track_rmse_m;
    config.maximum_track_descriptor_distance =
        options.sparse_voxel_max_descriptor_distance;
    config.maximum_position_uncertainty_m =
        options.sparse_voxel_max_uncertainty_m;
    config.minimum_camera_baseline_m = options.sparse_voxel_min_baseline_m;
    config.minimum_view_angle_deg = options.sparse_voxel_min_view_angle_deg;
    config.reference_overlap_radius_voxels =
        options.sparse_voxel_overlap_radius;
    config.maximum_reference_distance_m =
        options.sparse_voxel_max_reference_distance_m;
    config.minimum_reference_overlap_voxels =
        options.sparse_voxel_min_overlap_voxels;
    config.minimum_reference_overlap_ratio =
        options.sparse_voxel_min_overlap_ratio;
    return config;
}

ORB_SLAM3::SparseRgbVoxelEvidenceConfig MakeSparseRgbSegmentGateConfig(
    const CommandOptions& options) {
    ORB_SLAM3::SparseRgbVoxelEvidenceConfig config =
        MakeSparseRgbVoxelConfig(options);
    config.segment_gate_enabled = true;
    config.maximum_segment_anchor_age_frames =
        options.sparse_voxel_segment_max_anchor_age_frames;
    config.minimum_segment_overlap_voxels =
        options.sparse_voxel_segment_min_overlap_voxels;
    config.minimum_segment_overlap_ratio =
        options.sparse_voxel_segment_min_overlap_ratio;
    return config;
}

void WritePose(std::ostream& stream, const Sophus::SE3f& cameraFromMap,
               bool valid) {
    if (!valid) {
        stream << ",nan,nan,nan,nan,nan,nan,nan";
        return;
    }
    const Sophus::SE3f mapFromCamera = cameraFromMap.inverse();
    Eigen::Quaternionf quaternion(mapFromCamera.rotationMatrix());
    if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f) {
        stream << ",nan,nan,nan,nan,nan,nan,nan";
        return;
    }
    quaternion.normalize();
    const Eigen::Vector3f center = mapFromCamera.translation();
    stream << std::setprecision(9)
           << "," << center.x() << "," << center.y() << "," << center.z()
           << "," << quaternion.x() << "," << quaternion.y() << ","
           << quaternion.z() << "," << quaternion.w();
}

struct MapVioTrajectoryRow {
    double timestamp = 0.0;
    uint64_t segment_id = 0;
    double tx = 0.0;
    double ty = 0.0;
    double tz = 0.0;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double qw = 1.0;
};

using MapVioTrajectoryRows = std::map<int, MapVioTrajectoryRow>;

struct MapVioBootstrapFrame {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    uint64_t map_id = std::numeric_limits<uint64_t>::max();
    uint64_t coordinate_revision = 0;
    uint64_t recovery_epoch = 0;
    ORB_SLAM3::MapVioBackend::FrameInput input;
};

using MapVioBootstrapFrames = std::vector<
    MapVioBootstrapFrame,
    Eigen::aligned_allocator<MapVioBootstrapFrame>>;
constexpr std::size_t kMaximumMapVioBootstrapFrames = 600;

bool SeedMapVioFrameInertialState(
    ORB_SLAM3::MapVioBackend::FrameInput* frame,
    const ORB_SLAM3::FixedScaleImuInitializer::Result& initialization) {
    if (!frame || initialization.states.empty() ||
        !initialization.gravity_map.allFinite() ||
        !initialization.gyro_bias.allFinite() ||
        !initialization.acc_bias.allFinite()) {
        return false;
    }
    std::size_t upper = 0;
    while (upper < initialization.states.size() &&
           initialization.states[upper].timestamp <
               frame->initial_state.timestamp) {
        ++upper;
    }
    std::size_t lower = 0;
    Eigen::Vector3d velocity_odom;
    if (upper == 0) {
        velocity_odom = initialization.states.front().velocity_map;
    } else if (upper == initialization.states.size()) {
        velocity_odom = initialization.states.back().velocity_map;
    } else {
        lower = upper - 1;
        const auto& lowerState = initialization.states[lower];
        const auto& upperState = initialization.states[upper];
        if (!std::isfinite(lowerState.timestamp) ||
            !std::isfinite(upperState.timestamp) ||
            upperState.timestamp <= lowerState.timestamp) {
            return false;
        }
        const double alpha = std::max(0.0, std::min(1.0,
            (frame->initial_state.timestamp -
             lowerState.timestamp) /
                (upperState.timestamp - lowerState.timestamp)));
        velocity_odom = (1.0 - alpha) * lowerState.velocity_map +
                        alpha * upperState.velocity_map;
    }
    // Both values use the active SLAM-local world: the backend initializes
    // odometry from camera_from_local, and the inertial initializer expresses
    // velocity/gravity in that same local frame, independently of the
    // persistent feature-map coordinates.
    if (!velocity_odom.allFinite()) return false;
    frame->initial_state.velocity_odom = velocity_odom;
    frame->initial_state.bias = ORB_SLAM3::IMU::Bias(
        initialization.acc_bias.x(), initialization.acc_bias.y(),
        initialization.acc_bias.z(), initialization.gyro_bias.x(),
        initialization.gyro_bias.y(), initialization.gyro_bias.z());
    const ORB_SLAM3::IMU::Bias& bias = frame->initial_state.bias;
    return frame->initial_state.velocity_odom.allFinite() &&
           std::isfinite(bias.bax) && std::isfinite(bias.bay) &&
           std::isfinite(bias.baz) && std::isfinite(bias.bwx) &&
           std::isfinite(bias.bwy) && std::isfinite(bias.bwz);
}

void AccumulateMapVioHistory(
    const ORB_SLAM3::MapVioBackend::Result& result,
    MapVioTrajectoryRows* rows) {
    if (!rows ||
        result.history_states.size() != result.history_camera_from_odom.size()) {
        return;
    }
    for (std::size_t index = 0; index < result.history_states.size(); ++index) {
        const auto& state = result.history_states[index];
        const Sophus::SE3d& cameraFromOdom =
            result.history_camera_from_odom[index];
        if (state.frame_id > static_cast<uint64_t>(
                std::numeric_limits<int>::max()) ||
            !std::isfinite(state.timestamp) ||
            !cameraFromOdom.matrix().allFinite()) {
            continue;
        }
        const Sophus::SE3d odomFromCamera = cameraFromOdom.inverse();
        Eigen::Quaterniond quaternion(odomFromCamera.rotationMatrix());
        const Eigen::Vector3d center = odomFromCamera.translation();
        if (!center.allFinite() || !quaternion.coeffs().allFinite() ||
            quaternion.norm() <= 1e-12) {
            continue;
        }
        quaternion.normalize();
        MapVioTrajectoryRow row;
        row.timestamp = state.timestamp;
        row.segment_id = result.history_segment_id;
        row.tx = center.x();
        row.ty = center.y();
        row.tz = center.z();
        row.qx = quaternion.x();
        row.qy = quaternion.y();
        row.qz = quaternion.z();
        row.qw = quaternion.w();
        (*rows)[static_cast<int>(state.frame_id)] = row;
    }
}

void AccumulateMapVioBackendHistory(
    ORB_SLAM3::MapVioBackend* backend,
    MapVioTrajectoryRows* rows) {
    if (!backend || !rows) return;
    ORB_SLAM3::MapVioBackend::Result snapshot;
    if (backend->Snapshot(&snapshot, true))
        AccumulateMapVioHistory(snapshot, rows);
}

void PopulateMapVioVisualObservations(
    const ORB_SLAM3::TrackingFrameSnapshot& snapshot,
    const ORB_SLAM3::VisualLocalizationResult& prior,
    bool priorUsable, int frameIndex,
    const Sophus::SE3d& body_from_camera,
    ORB_SLAM3::MapVioBackend::FrameInput* input) {
    if (!input) return;
    const std::size_t localCount = std::min(
        snapshot.landmarks.size(),
        std::min(snapshot.keypoints.size(),
                 static_cast<std::size_t>(snapshot.descriptors.rows)));
    for (std::size_t index = 0; index < localCount; ++index) {
        const auto& landmark = snapshot.landmarks[index];
        if (!landmark.present || !landmark.valid ||
            landmark.id == ORB_SLAM3::kInvalidVisualTrackId ||
            !landmark.position.allFinite()) continue;
        ORB_SLAM3::MapVioBackend::LocalObservation observation;
        observation.measurement_id =
            (static_cast<uint64_t>(static_cast<uint32_t>(frameIndex)) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(index));
        observation.landmark_id = landmark.id;
        observation.pixel = Eigen::Vector2d(
            snapshot.keypoints[index].pt.x, snapshot.keypoints[index].pt.y);
        observation.initial_point_odom = landmark.position.cast<double>();
        input->local_observations.push_back(observation);
    }
    (void)body_from_camera;
    if (priorUsable && prior.T_camera_map.matrix().allFinite()) {
        input->has_map_anchor = true;
        input->map_anchor.camera_from_map =
            prior.T_camera_map.cast<double>();
        if (prior.pose_information_valid &&
            prior.pose_covariance.allFinite()) {
            input->map_anchor.covariance =
                prior.pose_covariance.cast<double>();
        } else {
            const double rotationSigma =
                std::isfinite(prior.pose_rotation_sigma_rad) &&
                        prior.pose_rotation_sigma_rad > 0.0f
                    ? std::max(0.03, static_cast<double>(
                                         prior.pose_rotation_sigma_rad))
                    : 0.0872664626;
            const double translationSigma =
                std::isfinite(prior.pose_translation_sigma_m) &&
                        prior.pose_translation_sigma_m > 0.0f
                    ? std::max(0.1, static_cast<double>(
                                        prior.pose_translation_sigma_m))
                    : 0.25;
            input->map_anchor.covariance.setZero();
            input->map_anchor.covariance.diagonal().head<3>().setConstant(
                rotationSigma * rotationSigma);
            input->map_anchor.covariance.diagonal().tail<3>().setConstant(
                translationSigma * translationSigma);
        }
        input->map_anchor.inliers = prior.inliers;
        input->map_anchor.reprojection_rmse_px = prior.reprojection_rmse;
    }
}

bool ReplayMapVioBootstrapFrames(
    const MapVioBootstrapFrames& queued,
    const ORB_SLAM3::FixedScaleImuInitializer::Result& initialization,
    uint64_t expectedMapId, uint64_t expectedCoordinateRevision,
    uint64_t expectedRecoveryEpoch,
    const ORB_SLAM3::MapVioBackend::Config& config,
    std::unique_ptr<ORB_SLAM3::MapVioBackend>* backend,
    int* lastFrame,
    std::size_t* acceptedFrames, std::size_t* rejectedFrames,
    ORB_SLAM3::MapVioBackend::Result* latestResult,
    bool* latestPoseValid, std::string* error) {
    const auto reject = [&](const std::string& reason) {
        if (rejectedFrames) ++*rejectedFrames;
        if (error) *error = reason;
        return false;
    };
    if (queued.empty() || !backend || !*backend || !lastFrame ||
        !acceptedFrames || !rejectedFrames ||
        !latestResult || !latestPoseValid) {
        return reject("empty bootstrap queue or invalid Map-VIO replay output");
    }
    if (*lastFrame >= 0)
        return reject("cannot replay bootstrap frames into a nonempty segment");
    if (initialization.map_id != expectedMapId ||
        initialization.coordinate_revision != expectedCoordinateRevision ||
        initialization.states.empty()) {
        return reject("fixed-scale initializer result does not match queued Atlas generation");
    }

    std::unique_ptr<ORB_SLAM3::MapVioBackend> candidateBackend(
        new ORB_SLAM3::MapVioBackend(config));
    std::string reason;
    if (!candidateBackend->SetGravity(initialization.gravity_map, &reason))
        return reject("cannot install initialized gravity in Map-VIO: " + reason);

    ORB_SLAM3::MapVioBackend::Result candidateResult;
    std::size_t candidateAcceptedFrames = 0;
    int candidateLastFrame = -1;
    for (std::size_t index = 0; index < queued.size(); ++index) {
        const MapVioBootstrapFrame& cached = queued[index];
        if (cached.map_id != expectedMapId ||
            cached.coordinate_revision != expectedCoordinateRevision ||
            cached.recovery_epoch != expectedRecoveryEpoch) {
            return reject("bootstrap queue crossed an Atlas generation boundary");
        }
        ORB_SLAM3::MapVioBackend::FrameInput input = cached.input;
        const uint64_t frameId = input.initial_state.frame_id;
        if (frameId > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            (index > 0 && frameId !=
                queued[index - 1].input.initial_state.frame_id + 1)) {
            return reject("bootstrap queue is not a contiguous query-frame chain");
        }
        if (index == 0) {
            input.imu_from_previous.reset();
        } else if (!input.imu_from_previous) {
            return reject("bootstrap queue is missing an exact IMU frame interval");
        }
        if (index == 0 &&
            !SeedMapVioFrameInertialState(&input, initialization))
            return reject("cannot seed cached frame from fixed-scale IMU solution");
        if (!candidateBackend->Process(input, &candidateResult, &reason,
                                       false)) {
            return reject("cached frame " + std::to_string(frameId) +
                          " rejected by Map-VIO: " + reason);
        }
        candidateLastFrame = static_cast<int>(frameId);
        if (candidateResult.local_valid &&
            candidateResult.camera_from_odom.matrix().allFinite()) {
            ++candidateAcceptedFrames;
        }
    }

    backend->swap(candidateBackend);
    *acceptedFrames += candidateAcceptedFrames;
    *lastFrame = candidateLastFrame;
    *latestResult = candidateResult;
    *latestPoseValid = candidateResult.local_valid &&
        candidateResult.camera_from_odom.matrix().allFinite();
    if (error) error->clear();
    std::cout << "[visual-localization] Map-VIO bootstrap replay: frames="
              << queued.size() << " globally_valid="
              << candidateAcceptedFrames << " last_frame="
              << candidateLastFrame << " history_rows="
              << "deferred_until_segment_close" << std::endl;
    return true;
}

bool WriteMapVioHistory(const std::string& path,
                        const MapVioTrajectoryRows& rows,
                        std::string* error) {
    if (path.empty()) {
        if (error) *error = "Map-VIO history output path is empty";
        return false;
    }
    fs::path output(path);
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open Map-VIO history output: " + path;
        return false;
    }
    stream << "frame_index,timestamp,pose_source,local_pose_valid,segment_id,"
              "odom_tx,odom_ty,odom_tz,odom_qx,odom_qy,odom_qz,odom_qw\n";
    stream << std::setprecision(12);
    for (const auto& entry : rows) {
        const MapVioTrajectoryRow& row = entry.second;
        stream << entry.first << "," << row.timestamp
               << ",map_vio_relative_local,1," << row.segment_id
               << "," << row.tx << "," << row.ty << "," << row.tz
               << "," << row.qx << "," << row.qy << "," << row.qz
               << "," << row.qw << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing Map-VIO history: " + path;
        return false;
    }
    std::cout << "[visual-localization] Map-VIO history written: " << path
              << " local_frames=" << rows.size() << std::endl;
    if (error) error->clear();
    return true;
}

float RotationStepDegrees(const Sophus::SE3f& leftCameraFromWorld,
                          const Sophus::SE3f& rightCameraFromWorld) {
    Eigen::Quaternionf left(leftCameraFromWorld.inverse().rotationMatrix());
    Eigen::Quaternionf right(rightCameraFromWorld.inverse().rotationMatrix());
    if (!left.coeffs().allFinite() || !right.coeffs().allFinite() ||
        left.norm() <= 1e-6f || right.norm() <= 1e-6f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    left.normalize();
    right.normalize();
    const float cosine = std::min(1.0f, std::max(
        -1.0f, std::abs(left.dot(right))));
    constexpr float kRadiansToDegrees = 57.29577951308232f;
    return 2.0f * std::acos(cosine) * kRadiansToDegrees;
}

// Convert a camera pose after the world coordinates have been changed by
// x_new = scale * R * x_old + t.  The pose is stored as T_camera_from_world;
// therefore the camera centre is transformed directly and the orientation is
// rotated with the world.
Sophus::SE3f TransformCameraByWorldSimilarity(
    const Sophus::SE3f& cameraFromOldWorld,
    const Sophus::SE3f& newWorldFromOldWorld,
    float scale = 1.0f) {
    if (!cameraFromOldWorld.matrix().allFinite() ||
        !newWorldFromOldWorld.matrix().allFinite() ||
        !std::isfinite(scale) || scale <= 0.0f) {
        return Sophus::SE3f();
    }
    const Sophus::SE3f oldWorldFromCamera = cameraFromOldWorld.inverse();
    const Eigen::Matrix3f newWorldRotation =
        newWorldFromOldWorld.rotationMatrix() *
        oldWorldFromCamera.rotationMatrix();
    const Eigen::Vector3f newCameraCenter =
        scale * newWorldFromOldWorld.rotationMatrix() *
            oldWorldFromCamera.translation() +
        newWorldFromOldWorld.translation();
    if (!newWorldRotation.allFinite() || !newCameraCenter.allFinite()) {
        return Sophus::SE3f();
    }
    return Sophus::SE3f(newWorldRotation, newCameraCenter).inverse();
}

bool WriteTrackDiagnostics(
    const std::string& path,
    const ORB_SLAM3::VisualFeatureObservationVector& observations,
    std::string* error) {
    using TrackIdentity = std::tuple<uint32_t, uint64_t, uint64_t, uint64_t>;
    struct TrackSamples {
        std::vector<Eigen::Vector3f,
                    Eigen::aligned_allocator<Eigen::Vector3f>> positions;
        int first_frame = std::numeric_limits<int>::max();
        int last_frame = std::numeric_limits<int>::min();
        int maximum_anchor_age_frames = -1;
        float maximum_uncertainty_m = -1.0f;
    };
    std::map<TrackIdentity, TrackSamples> tracks;
    for (const ORB_SLAM3::VisualFeatureObservation& observation :
         observations) {
        if (observation.track_id == ORB_SLAM3::kInvalidVisualTrackId ||
            !observation.position.allFinite()) {
            continue;
        }
        TrackSamples& track = tracks[TrackIdentity(
            observation.source_id, observation.bridge_generation,
            observation.segment_id, observation.track_id)];
        track.positions.push_back(observation.position);
        if (observation.frame_index >= 0) {
            track.first_frame = std::min(
                track.first_frame, observation.frame_index);
            track.last_frame = std::max(
                track.last_frame, observation.frame_index);
        }
        if (std::isfinite(observation.position_uncertainty_m) &&
            observation.position_uncertainty_m >= 0.0f) {
            track.maximum_uncertainty_m = std::max(
                track.maximum_uncertainty_m,
                observation.position_uncertainty_m);
        }
        if (observation.anchor_age_frames >= 0) {
            track.maximum_anchor_age_frames = std::max(
                track.maximum_anchor_age_frames,
                observation.anchor_age_frames);
        }
    }

    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open track diagnostic output: " + path;
        return false;
    }
    stream << "source_id,bridge_generation,segment_id,track_id,"
              "observations,first_frame,last_frame,x,y,z,"
              "max_uncertainty_m,max_anchor_age_frames\n";
    stream << std::setprecision(9);
    for (const auto& item : tracks) {
        const TrackSamples& track = item.second;
        if (track.positions.empty()) continue;
        Eigen::Vector3f median = Eigen::Vector3f::Zero();
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<float> values;
            values.reserve(track.positions.size());
            for (const Eigen::Vector3f& position : track.positions) {
                values.push_back(position[axis]);
            }
            const std::size_t middle = values.size() / 2;
            std::nth_element(
                values.begin(), values.begin() + middle, values.end());
            median[axis] = values[middle];
        }
        stream << std::get<0>(item.first) << ","
               << std::get<1>(item.first) << ","
               << std::get<2>(item.first) << ","
               << std::get<3>(item.first) << ","
               << track.positions.size() << ","
               << (track.first_frame == std::numeric_limits<int>::max()
                       ? -1 : track.first_frame)
               << ","
               << (track.last_frame == std::numeric_limits<int>::min()
                       ? -1 : track.last_frame)
               << "," << median.x() << "," << median.y() << ","
               << median.z() << "," << track.maximum_uncertainty_m << ","
               << track.maximum_anchor_age_frames << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing track diagnostics: " + path;
        return false;
    }
    if (error) error->clear();
    return true;
}

// Write the finalized observation stream without coupling it to a map update.
// This is intentionally a flat CSV: it is useful for checking whether the
// backend-replayed geometry is sane before enabling it as update input.
bool WriteFinalizedObservationDiagnostics(
    const std::string& path,
    const ORB_SLAM3::VisualFeatureObservationVector& observations,
    const ORB_SLAM3::ExplorationSubmapObservationReport& report,
    std::string* error) {
    fs::path output(path);
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open finalized observation output: " + path;
        return false;
    }
    stream << "frame_index,timestamp,source_id,observation_origin,"
              "bridge_generation,segment_id,track_id,pixel_x,pixel_y,"
              "position_x,position_y,position_z,camera_x,camera_y,camera_z,"
              "position_uncertainty_m,local_position_uncertainty_m,"
              "bridge_translation_uncertainty_m,bridge_rotation_uncertainty_m,"
              "anchor_age_frames,triangulation_observations,geometry_source\n";
    stream << std::setprecision(9);
    for (const ORB_SLAM3::VisualFeatureObservation& observation : observations) {
        stream << observation.frame_index << "," << observation.timestamp << ","
               << observation.source_id << ","
               << static_cast<int>(observation.observation_origin) << ","
               << observation.bridge_generation << ","
               << observation.segment_id << ",";
        if (observation.track_id == ORB_SLAM3::kInvalidVisualTrackId)
            stream << "nan";
        else
            stream << observation.track_id;
        stream << "," << observation.pixel.x() << "," << observation.pixel.y()
               << "," << observation.position.x() << ","
               << observation.position.y() << "," << observation.position.z()
               << "," << observation.camera_center.x() << ","
               << observation.camera_center.y() << ","
               << observation.camera_center.z() << ","
               << observation.position_uncertainty_m << ","
               << observation.local_position_uncertainty_m << ","
               << observation.bridge_translation_uncertainty_m << ","
               << observation.bridge_rotation_uncertainty_m << ","
               << observation.anchor_age_frames << ","
               << observation.triangulation_observations << ","
               << static_cast<int>(observation.geometry_source) << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing finalized observation output: " + path;
        return false;
    }
    std::cout << "[visual-localization] finalized observations written: "
              << path << " rows=" << observations.size()
              << " stable_frames=" << report.stable_frames
              << " missing_landmarks=" << report.missing_final_landmarks
              << " rejected_geometry=" << report.rejected_geometry << std::endl;
    if (error) error->clear();
    return true;
}

bool WriteFeatureObservationDiagnostics(
    const std::string& path,
    const ORB_SLAM3::VisualFeatureMap& map,
    std::size_t preUpdateFeatureCount,
    const ORB_SLAM3::VisualFeatureObservationVector& observations,
    const ORB_SLAM3::VisualFeatureObservationAssociationVector& associations,
    std::string* error) {
    if (associations.size() != observations.size()) {
        if (error) {
            *error = "feature-observation association count does not match "
                     "the observation count";
        }
        return false;
    }

    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) {
            *error = "cannot open feature-observation diagnostic output: " +
                     path;
        }
        return false;
    }

    stream << "observation_index,associated,feature_index,appended,"
              "source_id,observation_origin,bridge_generation,segment_id,track_identity_known,"
              "track_id,frame_index,timestamp,triangulation_observations,"
              "geometry_source,has_camera_center,observation_x,observation_y,"
              "observation_z,feature_x,feature_y,feature_z,camera_x,camera_y,"
              "camera_z,position_residual_m,descriptor_distance,"
              "view_distance_m,anchor_age_frames,local_uncertainty_m,"
              "bridge_translation_uncertainty_m,"
              "bridge_rotation_uncertainty_m,position_uncertainty_m,"
              "feature_observations,feature_source_count,feature_lifecycle\n";
    stream << std::setprecision(9);

    const auto WriteFinite = [&](double value) {
        if (std::isfinite(value)) {
            stream << value;
        } else {
            stream << "nan";
        }
    };
    const ORB_SLAM3::VisualFeatureVector& features = map.Features();
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const ORB_SLAM3::VisualFeatureObservation& observation =
            observations[index];
        const std::size_t featureIndex = associations[index];
        const bool associated =
            featureIndex != ORB_SLAM3::kInvalidVisualFeatureIndex;
        if (associated && featureIndex >= features.size()) {
            if (error) {
                *error = "feature-observation association is outside the "
                         "updated map at observation " +
                         std::to_string(index);
            }
            return false;
        }

        stream << index << "," << (associated ? 1 : 0) << ",";
        if (associated) {
            stream << featureIndex << ","
                   << (featureIndex >= preUpdateFeatureCount ? 1 : 0);
        } else {
            stream << "-1,-1";
        }
        const bool trackKnown =
            observation.track_id != ORB_SLAM3::kInvalidVisualTrackId;
        stream << "," << observation.source_id
               << "," << static_cast<int>(observation.observation_origin)
               << "," << observation.bridge_generation
               << "," << observation.segment_id
               << "," << (trackKnown ? 1 : 0) << ",";
        if (trackKnown) {
            stream << observation.track_id;
        } else {
            stream << "-1";
        }
        stream << "," << observation.frame_index << ",";
        WriteFinite(observation.timestamp);
        stream << "," << observation.triangulation_observations
               << "," << static_cast<int>(observation.geometry_source)
               << "," << (observation.has_camera_center ? 1 : 0) << ",";
        WriteFinite(observation.position.x());
        stream << ",";
        WriteFinite(observation.position.y());
        stream << ",";
        WriteFinite(observation.position.z());

        float positionResidual = std::numeric_limits<float>::quiet_NaN();
        double descriptorDistance =
            std::numeric_limits<double>::quiet_NaN();
        float viewDistance = std::numeric_limits<float>::quiet_NaN();
        if (associated) {
            const ORB_SLAM3::VisualFeature& feature = features[featureIndex];
            stream << ",";
            WriteFinite(feature.position.x());
            stream << ",";
            WriteFinite(feature.position.y());
            stream << ",";
            WriteFinite(feature.position.z());
            positionResidual =
                (observation.position - feature.position).norm();
            if (!observation.descriptor.empty() &&
                observation.descriptor.type() == CV_8U &&
                observation.descriptor.total() == 32u &&
                !feature.descriptor.empty() &&
                feature.descriptor.type() == CV_8U &&
                feature.descriptor.total() == 32u) {
                descriptorDistance = cv::norm(
                    observation.descriptor.reshape(1, 1),
                    feature.descriptor.reshape(1, 1), cv::NORM_HAMMING);
            }
            if (observation.has_camera_center &&
                observation.camera_center.allFinite() &&
                feature.position.allFinite()) {
                viewDistance =
                    (observation.camera_center - feature.position).norm();
            }
        } else {
            stream << ",nan,nan,nan";
        }

        stream << ",";
        if (observation.has_camera_center) {
            WriteFinite(observation.camera_center.x());
            stream << ",";
            WriteFinite(observation.camera_center.y());
            stream << ",";
            WriteFinite(observation.camera_center.z());
        } else {
            stream << "nan,nan,nan";
        }
        stream << ",";
        WriteFinite(positionResidual);
        stream << ",";
        WriteFinite(descriptorDistance);
        stream << ",";
        WriteFinite(viewDistance);
        stream << "," << observation.anchor_age_frames << ",";
        WriteFinite(observation.local_position_uncertainty_m);
        stream << ",";
        WriteFinite(observation.bridge_translation_uncertainty_m);
        stream << ",";
        WriteFinite(observation.bridge_rotation_uncertainty_m);
        stream << ",";
        WriteFinite(observation.position_uncertainty_m);
        if (associated) {
            const ORB_SLAM3::VisualFeature& feature = features[featureIndex];
            stream << "," << feature.observations
                   << "," << feature.source_count
                   << "," << static_cast<int>(feature.lifecycle);
        } else {
            stream << ",-1,-1,-1";
        }
        stream << "\n";
    }
    if (!stream.good()) {
        if (error) {
            *error = "failed while writing feature-observation diagnostics: " +
                     path;
        }
        return false;
    }
    if (error) error->clear();
    return true;
}

struct ObservationOriginUpdateStats {
    std::size_t observations = 0;
    std::size_t associated_observations = 0;
    std::size_t appended_observations = 0;
    std::size_t appended_features = 0;
    std::size_t exclusively_appended_features = 0;
};

ObservationOriginUpdateStats CountObservationOriginUpdate(
    const ORB_SLAM3::VisualFeatureObservationVector& observations,
    const ORB_SLAM3::VisualFeatureObservationAssociationVector& associations,
    std::size_t preUpdateFeatureCount,
    ORB_SLAM3::VisualObservationOrigin origin) {
    ObservationOriginUpdateStats result;
    std::set<std::size_t> selectedFeatures;
    std::set<std::size_t> otherFeatures;
    const uint8_t selectedOrigin = static_cast<uint8_t>(origin);
    for (std::size_t index = 0;
         index < observations.size() && index < associations.size(); ++index) {
        const bool selected =
            observations[index].observation_origin == selectedOrigin;
        if (selected) ++result.observations;
        const std::size_t featureIndex = associations[index];
        if (featureIndex == ORB_SLAM3::kInvalidVisualFeatureIndex) continue;
        if (selected) ++result.associated_observations;
        if (featureIndex < preUpdateFeatureCount) continue;
        if (selected) {
            ++result.appended_observations;
            selectedFeatures.insert(featureIndex);
        } else {
            otherFeatures.insert(featureIndex);
        }
    }
    result.appended_features = selectedFeatures.size();
    for (const std::size_t featureIndex : selectedFeatures) {
        if (otherFeatures.count(featureIndex) == 0) {
            ++result.exclusively_appended_features;
        }
    }
    return result;
}

bool WriteFeatureTrackProvenance(
    const std::string& path,
    const ORB_SLAM3::VisualFeatureMap& map,
    std::size_t preUpdateFeatureCount,
    const ORB_SLAM3::VisualFeatureObservationVector& observations,
    const ORB_SLAM3::VisualFeatureObservationAssociationVector& associations,
    const ORB_SLAM3::SparseRgbVoxelAuditReport& auditReport,
    std::string* error) {
    if (associations.size() != observations.size()) {
        if (error) {
            *error = "feature-observation association count does not match "
                     "the observation count";
        }
        return false;
    }
    if (preUpdateFeatureCount > map.Size()) {
        if (error) {
            *error = "reference feature count exceeds the updated map size";
        }
        return false;
    }
    // Fixed-pose refinement runs after the sparse RGB audit and may reject
    // whole tracks or individual reprojection outliers.  The observations
    // passed here must therefore be a subset of the audit output.
    if (auditReport.accepted_observations < observations.size()) {
        if (error) {
            *error = "sparse RGB audit accepted-observation count is smaller "
                     "than the refined update input";
        }
        return false;
    }

    using TrackIdentity = std::tuple<uint32_t, uint64_t, uint64_t, uint64_t>;
    using FeatureTrackIdentity =
        std::tuple<std::size_t, uint32_t, uint64_t, uint64_t, uint64_t>;
    std::map<TrackIdentity,
             const ORB_SLAM3::SparseRgbAdmittedTrackEvidence*> evidenceByTrack;
    std::size_t emittedObservationCount = 0;
    for (const ORB_SLAM3::SparseRgbAdmittedTrackEvidence& evidence :
         auditReport.admitted_tracks) {
        const TrackIdentity identity(
            evidence.source_id, evidence.bridge_generation,
            evidence.segment_id, evidence.track_id);
        const bool finiteStatistics =
            std::isfinite(evidence.position_rmse_m) &&
            std::isfinite(evidence.mean_descriptor_distance) &&
            std::isfinite(evidence.maximum_descriptor_distance) &&
            std::isfinite(evidence.maximum_position_uncertainty_m) &&
            std::isfinite(evidence.maximum_camera_baseline_m) &&
            std::isfinite(evidence.maximum_view_angle_deg);
        if (evidence.track_id == ORB_SLAM3::kInvalidVisualTrackId ||
            evidence.emitted_observation_count == 0 ||
            evidence.unique_observation_count <
                evidence.emitted_observation_count ||
            !finiteStatistics ||
            evidence.maximum_position_uncertainty_m < -1.0f) {
            if (error) {
                *error = "sparse RGB audit contains incomplete admitted-track "
                         "statistics";
            }
            return false;
        }
        if (!evidenceByTrack.emplace(identity, &evidence).second) {
            if (error) {
                *error = "sparse RGB audit contains a duplicate admitted "
                         "track identity";
            }
            return false;
        }
        emittedObservationCount += evidence.emitted_observation_count;
    }
    if (emittedObservationCount < observations.size()) {
        if (error) {
            *error = "admitted-track emitted-observation count is smaller "
                     "than the refined update input";
        }
        return false;
    }

    std::map<TrackIdentity, std::size_t> observationsByTrack;
    std::map<FeatureTrackIdentity, std::size_t> associatedRows;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const ORB_SLAM3::VisualFeatureObservation& observation =
            observations[index];
        if (observation.track_id == ORB_SLAM3::kInvalidVisualTrackId) {
            if (error) {
                *error = "an audited update observation has no track identity";
            }
            return false;
        }
        const TrackIdentity trackIdentity(
            observation.source_id, observation.bridge_generation,
            observation.segment_id, observation.track_id);
        if (evidenceByTrack.count(trackIdentity) == 0) {
            if (error) {
                *error = "an update observation has no admitted-track quality "
                         "record";
            }
            return false;
        }
        ++observationsByTrack[trackIdentity];

        const std::size_t featureIndex = associations[index];
        if (featureIndex == ORB_SLAM3::kInvalidVisualFeatureIndex) continue;
        if (featureIndex >= map.Size()) {
            if (error) {
                *error = "feature-observation association is outside the "
                         "updated map at observation " +
                         std::to_string(index);
            }
            return false;
        }
        ++associatedRows[FeatureTrackIdentity(
            featureIndex, observation.source_id,
            observation.bridge_generation, observation.segment_id,
            observation.track_id)];
    }
    for (const auto& item : observationsByTrack) {
        const auto evidence = evidenceByTrack.find(item.first);
        if (evidence == evidenceByTrack.end() ||
            item.second > evidence->second->emitted_observation_count) {
            if (error) {
                *error = "refined track observation count exceeds its sparse "
                         "RGB audit record";
            }
            return false;
        }
    }

    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open feature provenance output: " + path;
        return false;
    }
    stream << "schema_version,map_feature_count,map_fingerprint,"
              "reference_feature_count,feature_index,is_appended,source_id,"
              "bridge_generation,segment_id,track_id,"
              "associated_observations,unique_observation_count,"
              "emitted_observation_count,"
              "maximum_triangulation_observations,"
              "maximum_camera_baseline_m,maximum_view_angle_deg,"
              "view_bin_count,position_rmse_m,mean_descriptor_distance,"
              "maximum_descriptor_distance,maximum_position_uncertainty_m,"
              "maximum_anchor_age_frames,"
              "missing_anchor_age_observations\n";
    stream << std::setprecision(9);
    const uint64_t mapFingerprint = map.PrefixFingerprint(map.Size());
    for (const auto& row : associatedRows) {
        const std::size_t featureIndex = std::get<0>(row.first);
        const TrackIdentity trackIdentity(
            std::get<1>(row.first), std::get<2>(row.first),
            std::get<3>(row.first), std::get<4>(row.first));
        const auto evidence = evidenceByTrack.find(trackIdentity);
        if (evidence == evidenceByTrack.end()) {
            if (error) {
                *error = "associated feature track has no quality record";
            }
            return false;
        }
        const ORB_SLAM3::SparseRgbAdmittedTrackEvidence& quality =
            *evidence->second;
        stream << 1 << "," << map.Size() << "," << mapFingerprint << ","
               << preUpdateFeatureCount << "," << featureIndex << ","
               << (featureIndex >= preUpdateFeatureCount ? 1 : 0) << ","
               << quality.source_id << "," << quality.bridge_generation
               << "," << quality.segment_id << "," << quality.track_id
               << "," << row.second << ","
               << quality.unique_observation_count << ","
               << quality.emitted_observation_count << ","
               << quality.maximum_triangulation_observations << ","
               << quality.maximum_camera_baseline_m << ","
               << quality.maximum_view_angle_deg << ","
               << quality.view_bin_count << "," << quality.position_rmse_m
               << "," << quality.mean_descriptor_distance << ","
               << quality.maximum_descriptor_distance << ","
               << quality.maximum_position_uncertainty_m << ","
               << quality.maximum_anchor_age_frames << ","
               << quality.missing_anchor_age_observations << "\n";
    }
    if (!stream.good()) {
        if (error) {
            *error = "failed while writing feature provenance: " + path;
        }
        return false;
    }
    if (error) error->clear();
    return true;
}

bool WriteSegmentAuditDiagnostics(
    const std::string& path,
    const ORB_SLAM3::SparseRgbVoxelAuditReport& report,
    std::string* error) {
    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open segment audit output: " + path;
        return false;
    }
    stream << "source_id,bridge_generation,segment_id,qualified_tracks,"
              "qualified_voxels,reference_overlap_voxels,"
              "reference_overlap_ratio,max_anchor_age_frames,"
              "missing_anchor_age_observations,anchor_age_passed,"
              "overlap_count_passed,overlap_ratio_passed,accepted\n";
    stream << std::setprecision(9);
    for (const ORB_SLAM3::SparseRgbSegmentAudit& segment : report.segments) {
        stream << segment.source_id << ","
               << segment.bridge_generation << ","
               << segment.segment_id << ","
               << segment.qualified_tracks << ","
               << segment.qualified_voxels << ","
               << segment.reference_overlap_voxels << ","
               << segment.reference_overlap_ratio << ","
               << segment.maximum_anchor_age_frames << ","
               << segment.missing_anchor_age_observations << ","
               << (segment.anchor_age_passed ? 1 : 0) << ","
               << (segment.overlap_count_passed ? 1 : 0) << ","
               << (segment.overlap_ratio_passed ? 1 : 0) << ","
               << (segment.accepted ? 1 : 0) << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing segment audit: " + path;
        return false;
    }
    if (error) error->clear();
    return true;
}

std::size_t CollectFallbackObservationsLocal(
    const ORB_SLAM3::TrackingFrameSnapshot& snapshot,
    const Sophus::SE3f& slamCameraFromLocal,
    const RuntimeSettings& runtime,
    const ORB_SLAM3::VisualLandmarkGeometryConfig& geometryConfig,
    const cv::Mat& depthMeters,
    int frameIndex,
    double timestamp,
    uint32_t sourceId,
    int anchorAgeFrames,
    const Sophus::SE3f* fixedCameraFromMap,
    std::size_t maximumPerFrame,
    ORB_SLAM3::LocalVisualFeatureObservationVector* output,
    ORB_SLAM3::VisualLandmarkGeometryReport* geometryReport) {
    if (geometryReport) {
        *geometryReport = ORB_SLAM3::VisualLandmarkGeometryReport();
    }
    if (!output || maximumPerFrame == 0 ||
        !slamCameraFromLocal.matrix().allFinite()) {
        return 0;
    }

    const std::vector<cv::KeyPoint>& keypoints = snapshot.keypoints;
    const cv::Mat& descriptors = snapshot.descriptors;
    const std::size_t count = std::min(
        keypoints.size(), static_cast<std::size_t>(descriptors.rows));
    const std::size_t usableCount = std::min(count, snapshot.landmarks.size());
    if (count == 0 || descriptors.type() != CV_8U || descriptors.cols != 32) {
        return 0;
    }

    ORB_SLAM3::VisualLandmarkGeometrySampleVector geometrySamples;
    std::vector<std::size_t> geometrySourceIndices;
    geometrySamples.reserve(snapshot.landmarks.size());
    geometrySourceIndices.reserve(snapshot.landmarks.size());
    std::size_t nonNullLandmarks = 0;
    std::size_t invalidLandmarks = 0;
    for (std::size_t index = 0; index < snapshot.landmarks.size(); ++index) {
        const ORB_SLAM3::TrackedLandmarkSnapshot& landmark =
            snapshot.landmarks[index];
        if (!landmark.present) continue;
        ++nonNullLandmarks;
        if (!landmark.valid) {
            ++invalidLandmarks;
            continue;
        }
        ORB_SLAM3::VisualLandmarkGeometrySample sample;
        sample.position = landmark.position;
        sample.camera_centers = landmark.camera_centers;
        sample.camera_group_ids = landmark.camera_group_ids;
        geometrySamples.push_back(std::move(sample));
        geometrySourceIndices.push_back(index);
    }
    std::vector<ORB_SLAM3::VisualLandmarkGeometryDecision> sampleDecisions;
    ORB_SLAM3::VisualLandmarkGeometryReport localGeometryReport;
    std::string geometryError;
    if (!ORB_SLAM3::VisualFeatureMap::EvaluateLandmarkGeometry(
            geometrySamples, geometryConfig, &sampleDecisions,
            &localGeometryReport, &geometryError)) {
        return 0;
    }
    std::vector<bool> geometryAccepted(snapshot.landmarks.size(), false);
    for (std::size_t index = 0; index < geometrySourceIndices.size(); ++index) {
        geometryAccepted[geometrySourceIndices[index]] =
            index < sampleDecisions.size() && sampleDecisions[index].accepted;
    }
    localGeometryReport.input_landmarks = snapshot.landmarks.size();
    localGeometryReport.non_null_landmarks = nonNullLandmarks;
    localGeometryReport.null_landmark_slots =
        snapshot.landmarks.size() - nonNullLandmarks;
    localGeometryReport.rejected_invalid_landmark = invalidLandmarks;
    if (geometryReport) *geometryReport = localGeometryReport;

    const Sophus::SE3f localFromCamera = slamCameraFromLocal.inverse();
    if (!localFromCamera.matrix().allFinite()) return 0;
    const Eigen::Vector3f localCameraCenter = localFromCamera.translation();
    if (!localCameraCenter.allFinite()) return 0;
    Sophus::SE3f fixedMapFromCamera;
    const bool haveFixedMapCamera = fixedCameraFromMap &&
        fixedCameraFromMap->matrix().allFinite();
    if (haveFixedMapCamera) fixedMapFromCamera = fixedCameraFromMap->inverse();

    ORB_SLAM3::LocalVisualFeatureObservationVector candidates;
    candidates.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        if (index >= static_cast<std::size_t>(descriptors.rows) ||
            descriptors.row(static_cast<int>(index)).total() != 32) {
            continue;
        }

        Eigen::Vector3f localPosition = Eigen::Vector3f::Zero();
        bool validPosition = false;
        const ORB_SLAM3::TrackedLandmarkSnapshot* trackedLandmark = nullptr;
        if (index < usableCount) {
            const ORB_SLAM3::TrackedLandmarkSnapshot& landmark =
                snapshot.landmarks[index];
            if (landmark.valid && index < geometryAccepted.size() &&
                geometryAccepted[index]) {
                localPosition = landmark.position;
                if (localPosition.allFinite()) {
                    validPosition = true;
                    trackedLandmark = &landmark;
                }
            }
        }

        // A newly created RGB-D point may not yet be associated with a SLAM
        // MapPoint. Its measured depth can still provide a local-frame
        // candidate; the segment transform is applied only after collection.
        if (!validPosition && !depthMeters.empty()) {
            const cv::Point2f pixel = keypoints[index].pt;
            const int x = static_cast<int>(std::lround(pixel.x));
            const int y = static_cast<int>(std::lround(pixel.y));
            const float depth = DepthSample(depthMeters, x, y);
            if (std::isfinite(depth) && depth > 0.05f &&
                runtime.camera.fx > 0.0f && runtime.camera.fy > 0.0f) {
                const Eigen::Vector3f cameraPoint(
                    (pixel.x - runtime.camera.cx) * depth / runtime.camera.fx,
                    (pixel.y - runtime.camera.cy) * depth / runtime.camera.fy,
                    depth);
                localPosition = localFromCamera * cameraPoint;
                validPosition = localPosition.allFinite();
            }
        }
        if (!validPosition) continue;

        ORB_SLAM3::LocalVisualFeatureObservation observation;
        observation.local_position = localPosition;
        observation.local_camera_center = localCameraCenter;
        observation.has_camera_center = true;
        observation.pixel = Eigen::Vector2f(
            keypoints[index].pt.x, keypoints[index].pt.y);
        observation.local_from_camera_rotation =
            localFromCamera.rotationMatrix();
        observation.has_projection_geometry =
            observation.pixel.allFinite() &&
            observation.local_from_camera_rotation.allFinite();
        if (haveFixedMapCamera) {
            observation.fixed_map_camera_center =
                fixedMapFromCamera.translation();
            observation.fixed_map_from_camera_rotation =
                fixedMapFromCamera.rotationMatrix();
            observation.has_fixed_map_camera_pose =
                observation.fixed_map_camera_center.allFinite() &&
                observation.fixed_map_from_camera_rotation.allFinite();
        }
        observation.descriptor = descriptors.row(static_cast<int>(index)).clone();
        observation.timestamp = timestamp;
        observation.frame_index = frameIndex;
        observation.source_id = sourceId;
        observation.anchor_age_frames = anchorAgeFrames;
        if (trackedLandmark) {
            observation.track_id = trackedLandmark->id;
            observation.triangulation_observations = static_cast<uint32_t>(
                std::max(0, trackedLandmark->observations));
            observation.geometry_source =
                ORB_SLAM3::VisualObservationGeometrySource::
                    TRIANGULATED_MAP_POINT;
        } else {
            observation.geometry_source =
                ORB_SLAM3::VisualObservationGeometrySource::DEPTH_MEASUREMENT;
            // A depth-derived sample is retained for legacy RGB-D callers,
            // but the RGB-only sparse audit will require a tracked identity.
            const float depth = (localPosition - localCameraCenter).norm();
            observation.local_position_uncertainty_m =
                std::isfinite(depth) ? std::max(0.01f, 0.02f * depth)
                                     : -1.0f;
        }
        candidates.push_back(std::move(observation));
    }

    const std::size_t selected = std::min(maximumPerFrame, candidates.size());
    if (selected == candidates.size()) {
        output->insert(output->end(), candidates.begin(), candidates.end());
        return selected;
    }

    // Preserve samples across the whole image instead of retaining only the
    // first descriptors, which are often concentrated in one image region.
    for (std::size_t index = 0; index < selected; ++index) {
        const std::size_t source = (index * candidates.size()) / selected;
        output->push_back(std::move(candidates[source]));
    }
    return selected;
}

void CollectExplorationFeatures(
    const ORB_SLAM3::TrackingFrameSnapshot& snapshot,
    ORB_SLAM3::ExplorationSubmapFeatureVector* output) {
    if (!output) return;
    output->clear();
    if (!snapshot.valid || snapshot.descriptors.empty() ||
        snapshot.descriptors.type() != CV_8U ||
        snapshot.descriptors.cols != 32) {
        return;
    }
    const std::size_t count = std::min(
        snapshot.keypoints.size(),
        static_cast<std::size_t>(snapshot.descriptors.rows));
    output->reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const cv::Mat descriptor =
            snapshot.descriptors.row(static_cast<int>(index));
        if (descriptor.total() != 32) continue;
        ORB_SLAM3::ExplorationSubmapFeature feature;
        feature.pixel = Eigen::Vector2f(snapshot.keypoints[index].pt.x,
                                        snapshot.keypoints[index].pt.y);
        feature.octave = snapshot.keypoints[index].octave;
        feature.descriptor = descriptor.reshape(1, 1).clone();
        if (index < snapshot.landmarks.size()) {
            const ORB_SLAM3::TrackedLandmarkSnapshot& landmark =
                snapshot.landmarks[index];
            if (landmark.present && landmark.valid &&
                landmark.position.allFinite()) {
                feature.local_position = landmark.position;
                feature.track_id = landmark.id;
                feature.has_local_position = true;
            }
        }
        output->push_back(std::move(feature));
    }
}

struct DeferredUpdateFrame {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    int frame_index = -1;
    double timestamp = -1.0;
    std::string mode;
    std::string pose_source = "none";
    bool prior_accepted = false;
    bool selected_map_pose_valid = false;
    bool metric_ready = false;
    bool update_eligible = false;
    bool coordinate_reset = false;
    uint64_t map_id = std::numeric_limits<uint64_t>::max();
    uint64_t coordinate_revision = 0;
    uint64_t visual_recovery_epoch = 0;
    uint64_t bridge_generation = 0;
    bool local_pose_valid = false;
    Sophus::SE3f camera_from_local;
    bool has_anchor = false;
    bool trusted_map_pose = false;
    bool closed_gap_candidate = false;
    bool has_provisional_camera_from_map = false;
    bool persistent_reference_invalidated = false;
    Sophus::SE3f selected_camera_from_map;
    Sophus::SE3f provisional_camera_from_map;
    Sophus::SE3f trusted_camera_from_map;
    ORB_SLAM3::GlobalAnchorObservation anchor;
    ORB_SLAM3::LocalVisualFeatureObservationVector observations;
};

struct ClosedGapUpdateReport {
    std::size_t gaps_accepted = 0;
    std::size_t gaps_rejected = 0;
    std::size_t frames_accepted = 0;
    std::size_t observations_resolved = 0;
    std::size_t observations_rejected = 0;
    float minimum_scale = 0.0f;
    float maximum_scale = 0.0f;
    float last_scale = 0.0f;
};

struct ClosedGapTrajectoryPose {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    int frame_index = -1;
    double timestamp = -1.0;
    std::string mode;
    std::string pose_source = "none";
    bool prior_accepted = false;
    bool pose_valid = false;
    bool pose_trusted = false;
    bool pose_provisional = false;
    bool map_update_eligible = false;
    bool gap_refined = false;
    float gap_correction_ratio = 0.0f;
    Sophus::SE3f camera_from_map;
};

using ClosedGapTrajectory = std::vector<
    ClosedGapTrajectoryPose,
    Eigen::aligned_allocator<ClosedGapTrajectoryPose>>;

constexpr bool UpdateEligibleThisFrame(
    bool hasUpdateOutput,
    bool fallbackOrContinuous,
    bool slamValid,
    bool finalizedUpdateReplay,
    bool slamMetricReady,
    bool bridgeStable) {
    return hasUpdateOutput && fallbackOrContinuous && slamValid &&
           (finalizedUpdateReplay ? slamMetricReady : bridgeStable);
}

constexpr bool PermanentMapUpdateEligible(
    bool updateEligibleThisFrame,
    bool bridgeStable) {
    return updateEligibleThisFrame && bridgeStable;
}

constexpr bool ShouldCollectUpdateObservations(
    bool finalizedUpdateReplay,
    bool updateEligibleThisFrame,
    bool mapUpdateEligible) {
    return finalizedUpdateReplay ? mapUpdateEligible
                                 : updateEligibleThisFrame;
}

constexpr bool UpdateAllowedAfterCoordinateReset(
    bool coordinateReset, bool otherwiseEligible) {
    return !coordinateReset && otherwiseEligible;
}

// A provisional global pose may be emitted, but it must never be cached for
// finalized replay while the bridge is unstable.  Keep this invariant close
// to the policy helpers so a future gate change cannot silently reintroduce
// provisional observations into permanent-map updates.
static_assert(!ShouldCollectUpdateObservations(
                  true, /*updateEligibleThisFrame=*/true,
                  /*mapUpdateEligible=*/false),
              "finalized replay must reject provisional observations");
static_assert(ShouldCollectUpdateObservations(
                  true, /*updateEligibleThisFrame=*/true,
                  /*mapUpdateEligible=*/true),
              "finalized replay must retain stable observations");
static_assert(!UpdateEligibleThisFrame(
                  true, true, true, false, true, false),
              "online updates must reject an unstable bridge");
static_assert(UpdateEligibleThisFrame(
                  true, true, true, false, true, true),
              "online updates must retain stable frames");
static_assert(!UpdateAllowedAfterCoordinateReset(true, true),
              "a coordinate-reset frame must never update the map");

using DeferredUpdateFrameVector = std::vector<
    DeferredUpdateFrame, Eigen::aligned_allocator<DeferredUpdateFrame>>;

struct FinalizedLandmarkSnapshot {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    uint32_t observations = 0;
};

struct PostScanMapAlignmentRecord {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    uint64_t map_id = 0;
    // Fixed-scale readiness is tied to the exact coordinate generation that
    // produced the finalized local map.  A later Atlas coordinate reset must
    // therefore never inherit a readiness decision from an older generation.
    uint64_t coordinate_revision = 0;
    uint64_t capture_coordinate_revision = 0;
    uint64_t recovery_epoch = 0;
    uint64_t segment_id = std::numeric_limits<uint64_t>::max();
    bool whole_map_registration = false;
    std::string segment_processing_rejection;
    int first_frame_index = -1;
    int last_frame_index = -1;
    bool metric_alignment = true;
    bool disjoint_track_holdout = false;
    ORB_SLAM3::PostScanMapAlignmentAdapter::Result result;
    std::size_t usable_frames = 0;
    std::size_t candidate_observations = 0;
    std::size_t queued_observations = 0;
    std::size_t duplicate_observations = 0;
    ORB_SLAM3::PostScanLocalMapSnapshot::Report snapshot;
    ORB_SLAM3::PostScanAlignmentUncertainty::Result alignment_uncertainty;
    std::size_t input_correspondences = 0;
    std::size_t supported_frames = 0;
    std::size_t unsupported_frames = 0;
    std::size_t reprojection_rejected = 0;
};

using PostScanMapAlignmentRecordVector = std::vector<
    PostScanMapAlignmentRecord,
    Eigen::aligned_allocator<PostScanMapAlignmentRecord>>;

struct FinalizedReplayInput {
    ORB_SLAM3::FinalizedFramePoseVector poses;
    std::size_t final_map_landmarks = 0;
    // A query may finish with a newly created active map while the finalized
    // trajectory still contains frames from older Atlas maps.  Keep the
    // audited landmark snapshots keyed by their owning map id so replay can
    // resolve every coordinate generation instead of silently discarding
    // historical frames as "wrong map".
    std::unordered_map< uint64_t,
        std::unordered_map<uint64_t, FinalizedLandmarkSnapshot> >
        usable_landmarks_by_map;
};

std::string CsvSafe(const std::string& value);

struct PostScanObservationBuildReport {
    std::size_t usable_frames = 0;
    std::size_t candidate_observations = 0;
    std::size_t invalid_observations = 0;
    std::size_t missing_final_landmarks = 0;
    std::size_t output_views = 0;
    std::size_t supported_frames = 0;
    std::size_t unsupported_frames = 0;
    std::size_t reprojection_rejected = 0;
};

bool BuildPostScanMapObservations(
    uint64_t mapId,
    uint64_t finalCoordinateRevision,
    uint64_t segmentId,
    bool requireMetricFrames,
    const ORB_SLAM3::ExplorationSubmapFrameVector& frames,
    const ORB_SLAM3::FinalizedFramePoseVector& finalizedPoses,
    const ORB_SLAM3::ExplorationSubmapFinalLandmarkVector& finalizedLandmarks,
    const std::unordered_map<uint64_t, std::size_t>& landmarkIndices,
    const Eigen::Matrix4f& mapFromLocal,
    float alignmentUncertaintyM,
    const ORB_SLAM3::PostScanAlignmentUncertainty::Result* alignmentPosterior,
    const ORB_SLAM3::VisualCameraModel& camera,
    float orbScaleFactor,
    uint32_t sourceId,
    int minimumFrameGap,
    const std::vector<uint64_t>& verifiedTrackIds,
    const std::unordered_map<uint64_t, float>& landmarkUncertainties,
    const std::unordered_set<int>& existingViewFrameIndices,
    std::unordered_set<int>* registeredViewFrameIndices,
    std::vector<ORB_SLAM3::ObservationDelta::KeyFrameView>* outputViews,
    ORB_SLAM3::VisualFeatureObservationVector* output,
    PostScanObservationBuildReport* report,
    std::string* error,
    bool relaxedUpdateProfile,
    bool acceptedWholeMapAlignment) {
    if (!output || !outputViews || !registeredViewFrameIndices || !report) {
        if (error) *error = "null post-scan map observation output";
        return false;
    }
    PostScanObservationBuildReport localReport;
    const Eigen::Matrix3f linear = mapFromLocal.block<3, 3>(0, 0);
    const float determinant = linear.determinant();
    const float scale = determinant > 0.0f
        ? std::cbrt(determinant) : 0.0f;
    if (!mapFromLocal.allFinite() || !std::isfinite(scale) || scale <= 0.0f ||
        !std::isfinite(alignmentUncertaintyM) || alignmentUncertaintyM < 0.0f) {
        if (error) *error = "invalid post-scan map transform or uncertainty";
        return false;
    }
    const Eigen::Matrix3f mapFromLocalRotation = linear / scale;
    const Eigen::Vector3f translation = mapFromLocal.block<3, 1>(0, 3);
    const int viewFrameGap = std::max(1, minimumFrameGap);
    int lastAddedViewFrame = -1;

    const auto FindFinalizedPose = [&](const ORB_SLAM3::ExplorationSubmapFrame& frame)
        -> const ORB_SLAM3::FinalizedFramePose* {
        const ORB_SLAM3::FinalizedFramePose* best = nullptr;
        double bestDelta = std::numeric_limits<double>::infinity();
        for (const ORB_SLAM3::FinalizedFramePose& pose : finalizedPoses) {
            if (!pose.pose_valid || pose.lost ||
                pose.coordinate_revision != finalCoordinateRevision ||
                static_cast<uint64_t>(pose.map_id) != frame.map_id ||
                !pose.camera_from_world.matrix().allFinite()) {
                continue;
            }
            const double delta = std::abs(pose.timestamp - frame.timestamp);
            if (delta < bestDelta) {
                bestDelta = delta;
                best = &pose;
            }
        }
        return best && bestDelta <= 1e-4 ? best : nullptr;
    };

    ORB_SLAM3::PostScanFrameSupport::LandmarkPositionMap supportPositions;
    for (const auto& index : landmarkIndices) {
        if (index.second < finalizedLandmarks.size())
            supportPositions.emplace(index.first, finalizedLandmarks[index.second].position);
    }
    const std::unordered_set<uint64_t> verifiedIds(
        verifiedTrackIds.begin(), verifiedTrackIds.end());
    for (const ORB_SLAM3::ExplorationSubmapFrame& frame : frames) {
        if (frame.map_id != mapId || !frame.pose_valid ||
            (requireMetricFrames && !frame.metric_ready) ||
            frame.frame_index < 0 ||
            !std::isfinite(frame.timestamp)) {
            continue;
        }
        const ORB_SLAM3::FinalizedFramePose* finalizedPose =
            FindFinalizedPose(frame);
        if (!finalizedPose) continue;
        const Sophus::SE3f localFromCamera =
            finalizedPose->camera_from_world.inverse();
        if (!localFromCamera.matrix().allFinite()) continue;
        ++localReport.usable_frames;

        const Eigen::Vector3f mapCameraCenter =
            linear * localFromCamera.translation() + translation;
        const Eigen::Matrix3f mapFromCameraRotation =
            mapFromLocalRotation * localFromCamera.rotationMatrix();
        if (!mapCameraCenter.allFinite() ||
            !mapFromCameraRotation.allFinite()) {
            continue;
        }

        // A whole-map metric ICP may support expansion outside the matched
        // image region; each retained pixel still needs final local geometry.
        std::unordered_map<uint64_t, int> octavesByTrack;
        for (const auto& feature : frame.features) {
            if (feature.track_id != ORB_SLAM3::kInvalidVisualTrackId) {
                auto existing = octavesByTrack.emplace(feature.track_id, feature.octave);
                if (!existing.second) existing.first->second =
                    std::min(existing.first->second, feature.octave);
            }
        }
        std::vector<int> observationOctaves;
        observationOctaves.reserve(frame.observations.size());
        for (const auto& cached : frame.observations) {
            const auto octave = octavesByTrack.find(cached.track_id);
            observationOctaves.push_back(octave == octavesByTrack.end() ? 0 : octave->second);
        }
        ORB_SLAM3::PostScanFrameSupport::Result support;
        ORB_SLAM3::PostScanFrameSupport::Config supportConfig;
        supportConfig.pyramid_scale_factor = orbScaleFactor;
        if (relaxedUpdateProfile) {
            supportConfig.minimum_verified_landmarks = 3;
            supportConfig.minimum_image_grid_cells = 1;
            supportConfig.maximum_reprojection_error_px = 8.0f;
            supportConfig.accepted_whole_map_alignment = acceptedWholeMapAlignment;
        }
        if (!ORB_SLAM3::PostScanFrameSupport::Evaluate(
                finalizedPose->camera_from_world, camera,
                supportPositions, frame.observations, verifiedIds,
                supportConfig, &support, error,
                &observationOctaves)) return false;
        localReport.reprojection_rejected += support.reprojection_rejected_observations;
        if (!support.frame_supported) {
            ++localReport.unsupported_frames;
            continue;
        }
        ++localReport.supported_frames;
        for (std::size_t cachedIndex = 0;
             cachedIndex < frame.observations.size(); ++cachedIndex) {
            const auto& cached = frame.observations[cachedIndex];
            if (cachedIndex >= support.observation_supported.size() ||
                !support.observation_supported[cachedIndex]) continue;
            if (cached.track_id == ORB_SLAM3::kInvalidVisualTrackId ||
                cached.geometry_source !=
                    ORB_SLAM3::VisualObservationGeometrySource::
                        TRIANGULATED_MAP_POINT ||
                !cached.pixel.allFinite() || cached.frame_index < 0 ||
                !std::isfinite(cached.timestamp) || cached.descriptor.empty() ||
                cached.descriptor.type() != CV_8U ||
                cached.descriptor.total() != 32 ||
                !std::isfinite(cached.local_position_uncertainty_m) ||
                cached.local_position_uncertainty_m < -1.0f) {
                ++localReport.invalid_observations;
                continue;
            }
            const auto landmarkIndex = landmarkIndices.find(cached.track_id);
            if (landmarkIndex == landmarkIndices.end() ||
                landmarkIndex->second >= finalizedLandmarks.size()) {
                ++localReport.missing_final_landmarks;
                continue;
            }
            const ORB_SLAM3::ExplorationSubmapFinalLandmark& landmark =
                finalizedLandmarks[landmarkIndex->second];
            if (!landmark.position.allFinite()) {
                ++localReport.invalid_observations;
                continue;
            }

            ORB_SLAM3::VisualFeatureObservation observation;
            observation.position = linear * landmark.position + translation;
            observation.camera_center = mapCameraCenter;
            observation.pixel = cached.pixel;
            observation.octave = observationOctaves[cachedIndex];
            observation.inverse_sigma2 = std::pow(orbScaleFactor,
                -2.0f * std::max(0, observation.octave));
            observation.map_from_camera_rotation = mapFromCameraRotation;
            observation.descriptor = cached.descriptor.reshape(1, 1).clone();
            observation.timestamp = cached.timestamp;
            observation.frame_index = cached.frame_index;
            observation.source_id = sourceId;
            observation.observation_origin = static_cast<uint8_t>(
                ORB_SLAM3::VisualObservationOrigin::
                    POST_SCAN_MAP_REGISTRATION);
            observation.track_id = cached.track_id;
            observation.bridge_generation = finalCoordinateRevision;
            observation.segment_id = segmentId;
            observation.anchor_age_frames = -1;
            observation.triangulation_observations = std::max(
                cached.triangulation_observations, landmark.observations);
            const auto finalUncertainty = landmarkUncertainties.find(cached.track_id);
            const float localSigma = finalUncertainty != landmarkUncertainties.end()
                ? finalUncertainty->second : -1.0f;
            const float localUncertainty = localSigma >= 0.0f
                ? scale * localSigma : -1.0f;
            if (!std::isfinite(localUncertainty)) {
                ++localReport.invalid_observations;
                continue;
            }
            observation.local_position_uncertainty_m = localSigma;
            const float transformedPositionSigma = alignmentPosterior && alignmentPosterior->valid
                ? static_cast<float>(alignmentPosterior->PositionSigma(observation.position.cast<double>()))
                : alignmentUncertaintyM;
            observation.bridge_translation_uncertainty_m = transformedPositionSigma;
            observation.position_uncertainty_m =
                ORB_SLAM3::CombineIndependentPositionUncertaintyM(
                    localUncertainty, transformedPositionSigma);
            observation.has_camera_center = true;
            observation.has_projection_geometry = true;
            observation.geometry_source =
                ORB_SLAM3::VisualObservationGeometrySource::
                    TRIANGULATED_MAP_POINT;
            if (!observation.position.allFinite() ||
                !std::isfinite(observation.position_uncertainty_m)) {
                ++localReport.invalid_observations;
                continue;
            }
            output->push_back(std::move(observation));
            ++localReport.candidate_observations;
        }

        // Locally supported expansion is positive-only. Negative visibility
        // evidence continues to require direct reference-track support.
        if (support.supported_by_whole_map ||
            existingViewFrameIndices.count(frame.frame_index) != 0 ||
            registeredViewFrameIndices->count(frame.frame_index) != 0 ||
            (lastAddedViewFrame >= 0 &&
             frame.frame_index - lastAddedViewFrame < viewFrameGap)) {
            continue;
        }
        std::vector<cv::KeyPoint> keypoints;
        std::vector<cv::Mat> descriptorRows;
        keypoints.reserve(frame.features.size());
        descriptorRows.reserve(frame.features.size());
        for (const ORB_SLAM3::ExplorationSubmapFeature& feature :
                 frame.features) {
            if (!feature.pixel.allFinite() || feature.descriptor.empty() ||
                feature.descriptor.type() != CV_8U ||
                feature.descriptor.total() != 32) {
                continue;
            }
            cv::KeyPoint keypoint;
            keypoint.pt = cv::Point2f(feature.pixel.x(), feature.pixel.y());
            keypoint.octave = std::max(0, feature.octave);
            keypoints.push_back(keypoint);
            descriptorRows.push_back(feature.descriptor.reshape(1, 1));
        }
        if (keypoints.empty()) continue;
        cv::Mat descriptors(static_cast<int>(descriptorRows.size()), 32, CV_8U);
        for (std::size_t index = 0; index < descriptorRows.size(); ++index) {
            descriptorRows[index].copyTo(descriptors.row(
                static_cast<int>(index)));
        }
        Eigen::Matrix4f cameraFromMap = Eigen::Matrix4f::Identity();
        const Eigen::Matrix3f cameraFromMapRotation =
            mapFromCameraRotation.transpose();
        cameraFromMap.block<3, 3>(0, 0) = cameraFromMapRotation;
        cameraFromMap.block<3, 1>(0, 3) =
            -cameraFromMapRotation * mapCameraCenter;
        ORB_SLAM3::ObservationDelta::KeyFrameView view;
        // Cached features are already ideal mvKeysUn pixels.
        ORB_SLAM3::VisualCameraModel idealViewCamera = camera;
        idealViewCamera.distortion.clear();
        if (ORB_SLAM3::FeatureMapBeliefAdapter::MakeView(
                idealViewCamera, cameraFromMap, keypoints, descriptors, &view)) {
            outputViews->push_back(std::move(view));
            registeredViewFrameIndices->insert(frame.frame_index);
            lastAddedViewFrame = frame.frame_index;
            ++localReport.output_views;
        }
    }
    *report = localReport;
    if (error) error->clear();
    return true;
}

bool WritePostScanMapAlignmentDiagnostics(
    const std::string& path,
    const PostScanMapAlignmentRecordVector& records,
    std::string* error) {
    if (path.empty()) {
        if (error) error->clear();
        return true;
    }
    fs::path outputPath(path);
    if (!outputPath.parent_path().empty()) {
        fs::create_directories(outputPath.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open post-scan alignment report: " + path;
        return false;
    }
    stream << "map_id,coordinate_revision,registration_scope,metric_alignment,accepted,rejection_reason,segment_processing_rejection,source_seen,source_selected,"
              "target_seen,target_selected,feature_matches,ransac_inliers,"
              "ransac_ratio,icp_fitness_m2,voxel_overlap,scale,usable_frames,"
              "candidate_observations,queued_observations,duplicate_observations,"
              "conflicting_local_tracks,conflicting_target_landmarks,revision_mixed_tracks,"
              "recovery_mixed_tracks,wrong_coordinate_revision,unversioned_correspondences,"
              "tx,ty,tz,snapshot_input,snapshot_accepted,snapshot_refined,"
              "snapshot_reprojection_p95,snapshot_sigma_p95_m,input_correspondences,"
              "usable_correspondences,independent_support_frames,correspondence_rmse_m,"
              "correspondence_p95_m,supported_frames,unsupported_frames,reprojection_rejected,"
              "overlap_metric,capture_coordinate_revision,recovery_epoch,segment_id,"
              "first_frame_index,last_frame_index,training_sources,heldout_sources,heldout_inliers,"
              "heldout_inlier_ratio,heldout_voxel_overlap,heldout_rmse_m,disjoint_track_holdout,"
              "full_cloud_icp_attempted,full_cloud_icp_accepted,full_cloud_source_points,"
              "full_cloud_target_points,full_cloud_fitness_m2,full_cloud_source_overlap,"
              "full_cloud_target_overlap,full_cloud_correction_translation_m,"
              "full_cloud_correction_rotation_deg\n";
    stream << std::setprecision(9);
    for (const PostScanMapAlignmentRecord& record : records) {
        const auto& diagnostics = record.result.diagnostics;
        const auto& registration = diagnostics.registration;
        stream << record.map_id << ","
               << record.coordinate_revision << ","
               << (record.whole_map_registration ? "whole_map" : "segment") << ","
               << (record.metric_alignment ? 1 : 0) << ","
               << (diagnostics.accepted ? 1 : 0)
               << "," << CsvSafe(diagnostics.rejection_reason)
               << "," << CsvSafe(record.segment_processing_rejection)
               << "," << diagnostics.source_landmarks_seen
               << "," << diagnostics.source_landmarks_selected
               << "," << diagnostics.target_landmarks_seen
               << "," << diagnostics.target_landmarks_selected
               << "," << registration.featureMatches
               << "," << registration.ransacInliers
               << "," << registration.ransacInlierRatio
               << "," << registration.selectedIcpFitness
               << "," << registration.selectedVoxelOverlap
               << "," << diagnostics.transform_scale
               << "," << record.usable_frames
               << "," << record.candidate_observations
               << "," << record.queued_observations
               << "," << record.duplicate_observations
               << "," << diagnostics.conflicting_local_tracks
               << "," << diagnostics.conflicting_target_landmarks
               << "," << diagnostics.revision_mixed_tracks
               << "," << diagnostics.recovery_mixed_tracks
               << "," << diagnostics.wrong_coordinate_revision
               << "," << diagnostics.unversioned_correspondences
               << "," << record.result.map_from_local(0, 3)
               << "," << record.result.map_from_local(1, 3)
               << "," << record.result.map_from_local(2, 3)
               << "," << record.snapshot.input_landmarks
               << "," << record.snapshot.output_landmarks
               << "," << record.snapshot.refined_landmarks
               << "," << record.snapshot.output_normalized_reprojection_p95
               << "," << record.snapshot.output_position_sigma_p95_m
               << "," << record.input_correspondences
               << "," << diagnostics.usable_supplied_correspondences
               << "," << diagnostics.independent_support_frames
               << "," << diagnostics.correspondence_rmse_m
               << "," << diagnostics.correspondence_p95_m
               << "," << record.supported_frames
               << "," << record.unsupported_frames
               << "," << record.reprojection_rejected
               << ",paired_landmark_distance," << record.capture_coordinate_revision
               << "," << record.recovery_epoch << "," << record.segment_id
               << "," << record.first_frame_index << "," << record.last_frame_index
               << "," << registration.trainingSources << "," << registration.heldoutSources
               << "," << registration.heldoutInliers << "," << registration.heldoutInlierRatio
               << "," << registration.heldoutVoxelOverlap << "," << registration.heldoutRmse
               << "," << (record.disjoint_track_holdout ? 1 : 0)
               << "," << (diagnostics.whole_map_full_cloud_icp_attempted ? 1 : 0)
               << "," << (diagnostics.whole_map_full_cloud_icp_accepted ? 1 : 0)
               << "," << diagnostics.whole_map_full_cloud_source_points
               << "," << diagnostics.whole_map_full_cloud_target_points
               << "," << diagnostics.whole_map_full_cloud_fitness_m2
               << "," << diagnostics.whole_map_full_cloud_source_overlap
               << "," << diagnostics.whole_map_full_cloud_target_overlap
               << "," << diagnostics.whole_map_full_cloud_correction_translation_m
               << "," << diagnostics.whole_map_full_cloud_correction_rotation_deg
               << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed writing post-scan alignment report: " + path;
        return false;
    }
    if (error) error->clear();
    return true;
}

bool WritePostScanAppearanceAudit(
    const std::string& path,
    const ORB_SLAM3::PostScanAppearanceUpdate::Result& audit,
    const ORB_SLAM3::VisualCameraModel& camera,
    std::string* error) {
    if (audit.observations.size() != audit.associations.size() ||
        audit.observations.size() != audit.evidence.size()) {
        if (error) *error = "appearance evidence arrays differ in length";
        return false;
    }
    std::ofstream stream(path);
    if (!stream) { if (error) *error = "cannot open appearance audit report"; return false; }
    stream << "schema_version,source_id,frame_index,timestamp,feature_index,pixel_x,pixel_y,descriptor_hex,"
              "evidence_pass,leave_landmark_out,independent_inliers,leaveout_reprojection_error_px,"
              "qw,qx,qy,qz,tx,ty,tz,fx,fy,cx,cy,independent_feature_indices,octave\n";
    stream << std::setprecision(12);
    const char* hex = "0123456789abcdef";
    for (std::size_t i = 0; i < audit.observations.size(); ++i) {
        const auto& observation = audit.observations[i];
        const auto& evidence = audit.evidence[i];
        const auto pose = evidence.leaveout_camera_from_map;
        const auto q = pose.unit_quaternion();
        const auto t = pose.translation();
        std::string descriptorHex;
        const auto descriptor = observation.descriptor.reshape(1, 1);
        if (descriptor.type() != CV_8U || descriptor.total() != 32) return false;
        for (int j = 0; j < 32; ++j) {
            const unsigned char byte = descriptor.at<unsigned char>(0, j);
            descriptorHex.push_back(hex[byte >> 4]); descriptorHex.push_back(hex[byte & 15]);
        }
        stream << "1," << observation.source_id << ',' << observation.frame_index << ','
               << observation.timestamp << ',' << audit.associations[i] << ','
               << observation.pixel.x() << ',' << observation.pixel.y() << ',' << descriptorHex
               << ',' << (evidence.descriptor_verified ? 1 : 0) << ",1,"
               << evidence.independent_inliers << ',' << evidence.leaveout_reprojection_error_px << ','
               << q.w() << ',' << q.x() << ',' << q.y() << ',' << q.z() << ','
               << t.x() << ',' << t.y() << ',' << t.z() << ','
               << camera.fx << ',' << camera.fy << ',' << camera.cx << ',' << camera.cy << ",\"";
        for (std::size_t j = 0; j < evidence.independent_feature_indices.size(); ++j) {
            if (j > 0) stream << ';';
            stream << evidence.independent_feature_indices[j];
        }
        stream << "\"," << evidence.octave << '\n';
    }
    if (!stream.good()) { if (error) *error = "failed writing appearance audit report"; return false; }
    return true;
}

struct FinalizedUpdateReplayReport {
    bool local_mapping_idle = false;
    int local_mapping_remaining_keyframes = 0;
    double local_mapping_wait_ms = 0.0;
    std::size_t finalized_trajectory_frames = 0;
    std::size_t cached_frames = 0;
    std::size_t resolved_frames = 0;
    std::size_t unresolved_frames = 0;
    std::size_t wrong_map_frames = 0;
    std::size_t anchor_inputs = 0;
    std::size_t anchor_resolved = 0;
    std::size_t anchor_accepted = 0;
    std::size_t anchor_rejected = 0;
    std::size_t bridge_stable_frames = 0;
    std::size_t bridge_scale_validated_frames = 0;
    std::size_t bridge_se3_consistent_frames = 0;
    std::size_t bridge_translation_failed_frames = 0;
    std::size_t bridge_rotation_failed_frames = 0;
    int first_scale_validated_frame = -1;
    int first_se3_consistent_frame = -1;
    int first_bridge_stable_frame = -1;
    float anchor_translation_rmse_p50_m = 0.0f;
    float anchor_translation_rmse_max_m = 0.0f;
    float anchor_rotation_rmse_p50_deg = 0.0f;
    float anchor_rotation_rmse_max_deg = 0.0f;
    std::size_t cached_observations = 0;
    std::size_t resolved_observations = 0;
    std::size_t missing_landmark_observations = 0;
    std::size_t geometry_rejected_observations = 0;
    std::size_t final_map_landmarks = 0;
    std::size_t final_geometry_landmarks = 0;
    bool final_bridge_stable = false;
    ORB_SLAM3::GlobalAnchorState final_bridge_state =
        ORB_SLAM3::GlobalAnchorState::UNINITIALIZED;
    std::string final_bridge_blocking_reason = "no_estimate";
    float final_translation_rmse_m = 0.0f;
    float final_rotation_rmse_deg = 0.0f;
    bool final_scale_observable = false;
    bool final_scale_validated = false;
    float final_estimated_scale = 0.0f;
    float final_scale_mad = 0.0f;
    bool final_similarity_fit_valid = false;
    float final_similarity_scale = 0.0f;
    float final_similarity_rmse_m = 0.0f;
    std::size_t final_scale_pairs = 0;
};

bool MatchingFinalizedReplayInputs(
    const FinalizedUpdateReplayReport& left,
    const FinalizedUpdateReplayReport& right) {
    return left.local_mapping_idle == right.local_mapping_idle &&
           left.local_mapping_remaining_keyframes ==
               right.local_mapping_remaining_keyframes &&
           left.finalized_trajectory_frames ==
               right.finalized_trajectory_frames &&
           left.cached_frames == right.cached_frames &&
           left.cached_observations == right.cached_observations &&
           left.resolved_frames == right.resolved_frames &&
           left.unresolved_frames == right.unresolved_frames &&
           left.wrong_map_frames == right.wrong_map_frames &&
           left.anchor_inputs == right.anchor_inputs &&
           left.anchor_resolved == right.anchor_resolved &&
           left.final_map_landmarks == right.final_map_landmarks &&
           left.final_geometry_landmarks == right.final_geometry_landmarks;
}

struct FinalizedBridgeTraceRow {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    int frame_index = -1;
    double timestamp = -1.0;
    bool has_anchor = false;
    bool pose_resolved = false;
    bool same_map = false;
    bool anchor_attempted = false;
    bool anchor_accepted = false;
    bool anchor_rejected = false;
    std::string anchor_rejection_reason;
    int anchor_inliers = 0;
    float anchor_reprojection_rmse_px = 0.0f;
    Eigen::Vector3f prior_camera_center = Eigen::Vector3f::Constant(
        std::numeric_limits<float>::quiet_NaN());
    Eigen::Vector3f local_camera_center = Eigen::Vector3f::Constant(
        std::numeric_limits<float>::quiet_NaN());
    ORB_SLAM3::GlobalAnchorState state =
        ORB_SLAM3::GlobalAnchorState::UNINITIALIZED;
    uint64_t generation = 0;
    std::size_t window_size = 0;
    float translation_rmse_m = 0.0f;
    float rotation_rmse_deg = 0.0f;
    bool se3_consistent = false;
    bool scale_observable = false;
    bool scale_validated = false;
    float estimated_scale = 0.0f;
    float scale_mad = 0.0f;
    std::size_t scale_pairs = 0;
    bool similarity_fit_valid = false;
    float similarity_scale = 0.0f;
    float similarity_rmse_m = 0.0f;
    bool stable = false;
    std::string blocking_reason;
};

using FinalizedBridgeTrace = std::vector<
    FinalizedBridgeTraceRow,
    Eigen::aligned_allocator<FinalizedBridgeTraceRow>>;

std::string CsvSafe(const std::string& value);

float MedianSample(std::vector<float> samples) {
    if (samples.empty()) return 0.0f;
    const std::size_t middle = samples.size() / 2;
    std::nth_element(samples.begin(), samples.begin() + middle, samples.end());
    const float upper = samples[middle];
    if (samples.size() % 2 != 0) return upper;
    const float lower = *std::max_element(samples.begin(),
                                          samples.begin() + middle);
    return 0.5f * (lower + upper);
}

std::string FinalizedBridgeBlockingReason(
    const ORB_SLAM3::GlobalAnchorEstimator& bridge,
    const ORB_SLAM3::GlobalAnchorConfig& config) {
    if (!bridge.Valid()) return "no_estimate";
    if (bridge.WindowSize() < static_cast<std::size_t>(config.minimum_anchors)) {
        return "insufficient_anchors";
    }
    const bool translationFailed =
        !std::isfinite(bridge.TranslationRmseM()) ||
        bridge.TranslationRmseM() > config.maximum_translation_residual_m;
    const bool rotationFailed =
        !std::isfinite(bridge.RotationRmseDeg()) ||
        bridge.RotationRmseDeg() > config.maximum_rotation_residual_deg;
    if (translationFailed && rotationFailed) {
        return "translation_and_rotation_residual";
    }
    if (translationFailed) return "translation_residual";
    if (rotationFailed) return "rotation_residual";
    if (!bridge.ScaleObservable()) return "scale_unobservable";
    if (!bridge.ScaleValidated()) {
        const float testedScale = config.use_similarity_scale_fit
            ? bridge.SimilarityScale() : bridge.EstimatedScale();
        if (config.use_similarity_scale_fit &&
            !bridge.SimilarityFitValid()) {
            return "similarity_fit_unavailable";
        }
        if (testedScale < config.minimum_scale ||
            testedScale > config.maximum_scale) {
            return "scale_out_of_range";
        }
        if (config.use_similarity_scale_fit &&
            bridge.SimilarityRmseM() >
                config.maximum_similarity_rmse_m) {
            return "similarity_residual";
        }
        if (bridge.ScaleMad() > config.maximum_scale_mad) {
            return "scale_inconsistent";
        }
        return "scale_not_validated";
    }
    if (bridge.State() == ORB_SLAM3::GlobalAnchorState::DEGRADED) {
        return "degraded_or_anchor_gap";
    }
    if (!bridge.Stable()) return "stability_warmup";
    return "none";
}

bool WriteFinalizedBridgeTrace(const std::string& path,
                               const FinalizedBridgeTrace& trace,
                               std::string* error) {
    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open finalized bridge trace: " + path;
        return false;
    }
    stream << "frame_index,timestamp,has_anchor,pose_resolved,same_map,"
              "anchor_attempted,anchor_accepted,anchor_rejected,"
              "anchor_rejection_reason,anchor_inliers,"
              "anchor_reprojection_rmse_px,prior_cx,prior_cy,prior_cz,"
              "local_cx,local_cy,local_cz,state,generation,window_size,"
              "translation_rmse_m,rotation_rmse_deg,se3_consistent,"
              "scale_observable,scale_validated,estimated_scale,scale_mad,"
              "scale_pairs,similarity_fit_valid,similarity_scale,"
              "similarity_rmse_m,stable,blocking_reason\n";
    stream << std::setprecision(9);
    for (const FinalizedBridgeTraceRow& row : trace) {
        stream << row.frame_index << "," << row.timestamp << ","
               << (row.has_anchor ? 1 : 0) << ","
               << (row.pose_resolved ? 1 : 0) << ","
               << (row.same_map ? 1 : 0) << ","
               << (row.anchor_attempted ? 1 : 0) << ","
               << (row.anchor_accepted ? 1 : 0) << ","
               << (row.anchor_rejected ? 1 : 0) << ","
               << CsvSafe(row.anchor_rejection_reason) << ","
               << row.anchor_inliers << ","
               << row.anchor_reprojection_rmse_px << ","
               << row.prior_camera_center.x() << ","
               << row.prior_camera_center.y() << ","
               << row.prior_camera_center.z() << ","
               << row.local_camera_center.x() << ","
               << row.local_camera_center.y() << ","
               << row.local_camera_center.z() << ","
               << ORB_SLAM3::GlobalAnchorStateName(row.state) << ","
               << row.generation << "," << row.window_size << ","
               << row.translation_rmse_m << ","
               << row.rotation_rmse_deg << ","
               << (row.se3_consistent ? 1 : 0) << ","
               << (row.scale_observable ? 1 : 0) << ","
               << (row.scale_validated ? 1 : 0) << ","
               << row.estimated_scale << "," << row.scale_mad << ","
               << row.scale_pairs << ","
               << (row.similarity_fit_valid ? 1 : 0) << ","
               << row.similarity_scale << "," << row.similarity_rmse_m
               << "," << (row.stable ? 1 : 0) << ","
               << CsvSafe(row.blocking_reason) << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing finalized bridge trace: " + path;
        return false;
    }
    if (error) error->clear();
    return true;
}

const ORB_SLAM3::FinalizedFramePose* FindFinalizedFramePose(
    const ORB_SLAM3::FinalizedFramePoseVector& poses,
    double timestamp) {
    if (!std::isfinite(timestamp) || poses.empty()) return nullptr;
    const auto right = std::lower_bound(
        poses.begin(), poses.end(), timestamp,
        [](const ORB_SLAM3::FinalizedFramePose& pose, double value) {
            return pose.timestamp < value;
        });
    const ORB_SLAM3::FinalizedFramePose* best = nullptr;
    if (right != poses.end()) best = &*right;
    if (right != poses.begin()) {
        const ORB_SLAM3::FinalizedFramePose* left = &*(right - 1);
        if (!best || std::abs(left->timestamp - timestamp) <
                         std::abs(best->timestamp - timestamp)) {
            best = left;
        }
    }
    return best && std::abs(best->timestamp - timestamp) <= 1e-5
        ? best : nullptr;
}

// Rebind the value-only scan snapshot to the final backend keyframe poses.
// This is deliberately a scan-end operation: it does not modify Atlas
// objects or the published trajectory.  Build() then re-triangulates points
// from these revised observations and applies the normal reprojection and
// geometry gates.
struct TemporaryKeyframePoseRevision {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    double timestamp = std::numeric_limits<double>::quiet_NaN();
    Eigen::Matrix4f primary_from_local = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right_from_local = Eigen::Matrix4f::Identity();
    bool has_primary = false;
    bool has_right = false;
    const ORB_SLAM3::FinalizedFramePose* finalized = nullptr;
};

bool ApplyFinalizedKeyframePoseRevision(
    uint64_t mapId, uint64_t coordinateRevision,
    const ORB_SLAM3::FinalizedFramePoseVector& finalizedPoses,
    ORB_SLAM3::PostScanLocalMapSnapshot::LandmarkVector* landmarks,
    std::size_t* revisedKeyframes, std::size_t* revisedObservations,
    std::string* error) {
    if (!landmarks || !revisedKeyframes || !revisedObservations) {
        if (error) *error = "null temporary keyframe pose revision output";
        return false;
    }
    *revisedKeyframes = 0;
    *revisedObservations = 0;
    if (landmarks->empty()) {
        if (error) error->clear();
        return true;
    }

    std::map<uint64_t, TemporaryKeyframePoseRevision> revisions;
    for (auto& landmark : *landmarks) {
        for (const auto& observation : landmark.observations) {
            if (observation.keyframe_id == ORB_SLAM3::kInvalidVisualTrackId ||
                !std::isfinite(observation.timestamp) ||
                !observation.camera_from_local.allFinite()) {
                continue;
            }
            auto& revision = revisions[observation.keyframe_id];
            if (!std::isfinite(revision.timestamp))
                revision.timestamp = observation.timestamp;
            const bool sameTimestamp =
                std::abs(revision.timestamp - observation.timestamp) <= 1e-5;
            if (!sameTimestamp) continue;
            if (observation.camera_side == 0) {
                if (!revision.has_primary) {
                    revision.primary_from_local = observation.camera_from_local;
                    revision.has_primary = true;
                }
            } else if (!revision.has_right) {
                revision.right_from_local = observation.camera_from_local;
                revision.has_right = true;
            }
        }
    }

    for (auto& item : revisions) {
        TemporaryKeyframePoseRevision& revision = item.second;
        if (!std::isfinite(revision.timestamp)) continue;
        const ORB_SLAM3::FinalizedFramePose* best = nullptr;
        double bestDelta = std::numeric_limits<double>::infinity();
        for (const auto& pose : finalizedPoses) {
            if (!pose.pose_valid || pose.lost ||
                static_cast<uint64_t>(pose.map_id) != mapId ||
                pose.coordinate_revision != coordinateRevision ||
                !std::isfinite(pose.timestamp) ||
                !pose.camera_from_world.matrix().allFinite()) {
                continue;
            }
            const double delta = std::abs(pose.timestamp - revision.timestamp);
            if (delta < bestDelta) {
                best = &pose;
                bestDelta = delta;
            }
        }
        if (best && bestDelta <= 1e-5) revision.finalized = best;
    }

    for (auto& landmark : *landmarks) {
        for (auto& observation : landmark.observations) {
            const auto found = revisions.find(observation.keyframe_id);
            if (found == revisions.end() || !found->second.finalized) continue;
            const TemporaryKeyframePoseRevision& revision = found->second;
            const Eigen::Matrix4f primary =
                revision.finalized->camera_from_world.matrix();
            Eigen::Matrix4f replacement = primary;
            if (observation.camera_side != 0) {
                // Preserve the calibrated stereo extrinsic while replacing
                // only the primary keyframe pose.
                if (!revision.has_primary || !revision.has_right) continue;
                const Eigen::Matrix4f rightFromPrimary =
                    revision.right_from_local * revision.primary_from_local.inverse();
                if (!rightFromPrimary.allFinite()) continue;
                replacement = rightFromPrimary * primary;
            }
            if (!replacement.allFinite()) continue;
            if ((replacement - observation.camera_from_local).norm() <= 1e-6f)
                continue;
            observation.camera_from_local = replacement;
            ++*revisedObservations;
        }
    }
    for (const auto& item : revisions) {
        if (item.second.finalized) ++*revisedKeyframes;
    }
    if (error) error->clear();
    return true;
}

// Apply accepted scan-end pose corrections to the value-only finalized pose
// copy consumed by frame-support auditing.  Corrections are interpolated only
// by nearest timestamp inside a bounded keyframe interval; no Tracker pose is
// ever changed.
std::size_t ApplyTemporaryMonoPoseOverrides(
    uint64_t mapId, uint64_t coordinateRevision,
    const ORB_SLAM3::PostScanMonoGeometryRefiner::Report& refinement,
    ORB_SLAM3::FinalizedFramePoseVector* poses) {
    if (!poses || !refinement.accepted || refinement.pose_overrides.empty())
        return 0;
    std::size_t changed = 0;
    constexpr double kMaximumInterpolationGap = 0.50;
    for (ORB_SLAM3::FinalizedFramePose& pose : *poses) {
        if (!pose.pose_valid || pose.lost ||
            static_cast<uint64_t>(pose.map_id) != mapId ||
            pose.coordinate_revision != coordinateRevision ||
            !std::isfinite(pose.timestamp) ||
            !pose.camera_from_world.matrix().allFinite()) continue;
        const ORB_SLAM3::PostScanMonoGeometryRefiner::Report::PoseOverride* best = nullptr;
        double bestDelta = std::numeric_limits<double>::infinity();
        for (const auto& overridePose : refinement.pose_overrides) {
            if (!std::isfinite(overridePose.timestamp) ||
                !overridePose.initial_camera_from_local.allFinite() ||
                !overridePose.camera_from_local.allFinite()) continue;
            const double delta = std::abs(overridePose.timestamp - pose.timestamp);
            if (delta < bestDelta) {
                bestDelta = delta;
                best = &overridePose;
            }
        }
        if (!best || bestDelta > kMaximumInterpolationGap) continue;
        Eigen::Matrix4f coarseInverse = Eigen::Matrix4f::Identity();
        if (refinement.coarse_transform_applied) {
            coarseInverse = refinement.coarse_map_from_local.inverse();
            if (!coarseInverse.allFinite()) continue;
        }
        const Eigen::Matrix4f correction =
            best->camera_from_local * best->initial_camera_from_local.inverse();
        if (!correction.allFinite()) continue;
        const Eigen::Matrix4f corrected =
            correction * pose.camera_from_world.matrix() * coarseInverse;
        if (!corrected.allFinite()) continue;
        const Eigen::Matrix3f rotation = corrected.block<3,3>(0,0);
        if ((rotation.transpose()*rotation-Eigen::Matrix3f::Identity()).norm() > 2e-3f ||
            std::abs(rotation.determinant()-1.0f) > 2e-3f) continue;
        if ((corrected-pose.camera_from_world.matrix()).norm() <= 1e-6f) continue;
        pose.camera_from_world = Sophus::SE3f(
            rotation, corrected.block<3,1>(0,3));
        ++changed;
    }
    return changed;
}

bool CaptureFinalizedReplayInput(
    ORB_SLAM3::System& slam,
    ORB_SLAM3::Map* map,
    const ORB_SLAM3::VisualLandmarkGeometryConfig& geometryConfig,
    FinalizedReplayInput* input,
    std::string* error) {
    if (!map || !input) {
        if (error) *error = "finalized replay capture requires a map and output";
        return false;
    }

    FinalizedReplayInput captured;
    captured.poses = slam.GetFinalizedFramePoses();
    std::sort(captured.poses.begin(), captured.poses.end(),
              [](const ORB_SLAM3::FinalizedFramePose& left,
                 const ORB_SLAM3::FinalizedFramePose& right) {
                  return left.timestamp < right.timestamp;
              });
    std::vector<ORB_SLAM3::Map*> atlasMaps = slam.GetAllMaps();
    if (atlasMaps.empty()) atlasMaps.push_back(map);
    for (ORB_SLAM3::Map* atlasMap : atlasMaps) {
        if (!atlasMap) continue;
        const std::vector<ORB_SLAM3::MapPoint*> finalMapPoints =
            atlasMap->GetAllMapPoints();
        captured.final_map_landmarks += finalMapPoints.size();
        std::vector<ORB_SLAM3::VisualLandmarkGeometryDecision> geometryDecisions;
        ORB_SLAM3::VisualLandmarkGeometryReport geometryReport;
        std::string geometryError;
        if (!ORB_SLAM3::VisualFeatureMap::EvaluateMapPointGeometry(
                finalMapPoints, geometryConfig, &geometryDecisions,
                &geometryReport, &geometryError)) {
            if (error) {
                *error = "final map geometry evaluation failed for map " +
                         std::to_string(atlasMap->GetId()) + ": " + geometryError;
            }
            return false;
        }
        auto& landmarks = captured.usable_landmarks_by_map[atlasMap->GetId()];
        landmarks.reserve(finalMapPoints.size());
        for (std::size_t index = 0; index < finalMapPoints.size(); ++index) {
            ORB_SLAM3::MapPoint* point = finalMapPoints[index];
            if (!point || point->isBad() || index >= geometryDecisions.size() ||
                !geometryDecisions[index].accepted) continue;
            const Eigen::Vector3f position = point->GetWorldPos();
            if (!position.allFinite()) continue;
            FinalizedLandmarkSnapshot landmark;
            landmark.position = position;
            landmark.observations =
                static_cast<uint32_t>(std::max(0, point->Observations()));
            landmarks[static_cast<uint64_t>(point->mnId)] = landmark;
        }
    }

    *input = std::move(captured);
    if (error) error->clear();
    return true;
}

bool ReplayFinalizedUpdate(
    const FinalizedReplayInput& input,
    const DeferredUpdateFrameVector& frames,
    const ORB_SLAM3::GlobalAnchorConfig& anchorConfig,
    ORB_SLAM3::SessionSubmapAccumulator* primary,
    ORB_SLAM3::SessionSubmapAccumulator* alternate,
    FinalizedUpdateReplayReport* report,
    FinalizedBridgeTrace* trace,
    std::string* error) {
    if (!primary || !report || !trace) {
        if (error) *error = "finalized replay requires an accumulator";
        return false;
    }

    trace->clear();
    trace->reserve(frames.size());
    const bool localMappingIdle = report->local_mapping_idle;
    const int localMappingRemainingKeyframes =
        report->local_mapping_remaining_keyframes;
    const double localMappingWaitMs = report->local_mapping_wait_ms;
    *report = FinalizedUpdateReplayReport();
    report->local_mapping_idle = localMappingIdle;
    report->local_mapping_remaining_keyframes =
        localMappingRemainingKeyframes;
    report->local_mapping_wait_ms = localMappingWaitMs;
    std::vector<float> anchorTranslationRmse;
    std::vector<float> anchorRotationRmse;

    report->cached_frames = frames.size();
    for (const DeferredUpdateFrame& frame : frames) {
        report->cached_observations += frame.observations.size();
        report->anchor_inputs += frame.has_anchor ? 1u : 0u;
    }

    report->finalized_trajectory_frames = input.poses.size();
    report->final_map_landmarks = input.final_map_landmarks;
    for (const auto& entry : input.usable_landmarks_by_map) {
        report->final_geometry_landmarks += entry.second.size();
    }

    ORB_SLAM3::GlobalAnchorEstimator bridge(anchorConfig);
    uint64_t previousReplayMap = std::numeric_limits<uint64_t>::max();
    for (const DeferredUpdateFrame& frame : frames) {
        if (frame.coordinate_reset || frame.map_id != previousReplayMap) {
            primary->CloseActiveSegment();
            if (alternate) alternate->CloseActiveSegment();
            bridge.Reset();
        }
        previousReplayMap = frame.map_id;
        const ORB_SLAM3::FinalizedFramePose* pose =
            FindFinalizedFramePose(input.poses, frame.timestamp);
        const bool resolved = pose && !pose->lost &&
            pose->camera_from_world.matrix().allFinite();
        const bool sameMap = resolved &&
            frame.map_id != std::numeric_limits<uint64_t>::max() &&
            static_cast<uint64_t>(pose->map_id) == frame.map_id &&
            input.usable_landmarks_by_map.find(frame.map_id) !=
                input.usable_landmarks_by_map.end();
        if (sameMap) ++report->resolved_frames;
        else {
            ++report->unresolved_frames;
            if (resolved) ++report->wrong_map_frames;
        }

        ORB_SLAM3::GlobalAnchorUpdate bridgeUpdate;
        const bool anchorAttempted =
            frame.metric_ready && frame.has_anchor && sameMap;
        if (anchorAttempted) {
            ORB_SLAM3::GlobalAnchorObservation anchor = frame.anchor;
            anchor.slam_camera_from_local = pose->camera_from_world;
            ++report->anchor_resolved;
            if (bridge.AddAnchor(anchor, &bridgeUpdate)) {
                ++report->anchor_accepted;
            } else {
                ++report->anchor_rejected;
            }
        } else {
            bridge.Tick();
        }

        const bool enoughAnchors =
            bridge.WindowSize() >=
            static_cast<std::size_t>(anchorConfig.minimum_anchors);
        const bool translationConsistent =
            std::isfinite(bridge.TranslationRmseM()) &&
            bridge.TranslationRmseM() <=
                anchorConfig.maximum_translation_residual_m;
        const bool rotationConsistent =
            std::isfinite(bridge.RotationRmseDeg()) &&
            bridge.RotationRmseDeg() <=
                anchorConfig.maximum_rotation_residual_deg;
        const bool se3Consistent = bridge.Valid() && enoughAnchors &&
                                   translationConsistent &&
                                   rotationConsistent;
        if (se3Consistent) {
            ++report->bridge_se3_consistent_frames;
            if (report->first_se3_consistent_frame < 0) {
                report->first_se3_consistent_frame = frame.frame_index;
            }
        }
        if (enoughAnchors && !translationConsistent) {
            ++report->bridge_translation_failed_frames;
        }
        if (enoughAnchors && !rotationConsistent) {
            ++report->bridge_rotation_failed_frames;
        }
        if (bridgeUpdate.accepted && enoughAnchors) {
            anchorTranslationRmse.push_back(bridge.TranslationRmseM());
            anchorRotationRmse.push_back(bridge.RotationRmseDeg());
        }
        if (bridge.Stable()) ++report->bridge_stable_frames;
        if (bridge.ScaleValidated()) {
            ++report->bridge_scale_validated_frames;
            if (report->first_scale_validated_frame < 0) {
                report->first_scale_validated_frame = frame.frame_index;
            }
        }
        if (bridge.Stable() && report->first_bridge_stable_frame < 0) {
            report->first_bridge_stable_frame = frame.frame_index;
        }

        FinalizedBridgeTraceRow traceRow;
        traceRow.frame_index = frame.frame_index;
        traceRow.timestamp = frame.timestamp;
        traceRow.has_anchor = frame.has_anchor;
        traceRow.pose_resolved = resolved;
        traceRow.same_map = sameMap;
        traceRow.anchor_attempted = anchorAttempted;
        traceRow.anchor_accepted = bridgeUpdate.accepted;
        traceRow.anchor_rejected = bridgeUpdate.rejected;
        traceRow.anchor_rejection_reason = bridgeUpdate.rejection_reason;
        if (anchorAttempted) {
            traceRow.anchor_inliers = frame.anchor.inliers;
            traceRow.anchor_reprojection_rmse_px =
                frame.anchor.reprojection_rmse_px;
            traceRow.prior_camera_center =
                frame.anchor.prior_camera_from_map.inverse().translation();
            traceRow.local_camera_center =
                pose->camera_from_world.inverse().translation();
        }
        traceRow.state = bridge.State();
        traceRow.generation = bridge.Generation();
        traceRow.window_size = bridge.WindowSize();
        traceRow.translation_rmse_m = bridge.TranslationRmseM();
        traceRow.rotation_rmse_deg = bridge.RotationRmseDeg();
        traceRow.se3_consistent = se3Consistent;
        traceRow.scale_observable = bridge.ScaleObservable();
        traceRow.scale_validated = bridge.ScaleValidated();
        traceRow.estimated_scale = bridge.EstimatedScale();
        traceRow.scale_mad = bridge.ScaleMad();
        traceRow.scale_pairs = bridge.ScalePairCount();
        traceRow.similarity_fit_valid = bridge.SimilarityFitValid();
        traceRow.similarity_scale = bridge.SimilarityScale();
        traceRow.similarity_rmse_m = bridge.SimilarityRmseM();
        traceRow.stable = bridge.Stable();
        traceRow.blocking_reason =
            FinalizedBridgeBlockingReason(bridge, anchorConfig);
        trace->push_back(std::move(traceRow));

        const bool useSimilarity = anchorConfig.use_similarity_scale_fit &&
                                   bridge.SimilarityFitValid();
        const Sophus::SE3f replayMapFromLocal = useSimilarity
            ? bridge.SimilarityMapFromLocal() : bridge.MapFromLocal();
        const float replayScale = useSimilarity
            ? bridge.SimilarityScale() : 1.0f;
        const float replayTranslationRmse = useSimilarity
            ? std::max(bridge.TranslationRmseM(), bridge.SimilarityRmseM())
            : bridge.TranslationRmseM();
        primary->UpdateBridge(
            bridge.Generation(), bridge.Stable(), replayMapFromLocal,
            replayTranslationRmse, bridge.RotationRmseDeg(),
            frame.frame_index, bridgeUpdate.accepted, replayScale);
        if (alternate) {
            alternate->UpdateBridge(
                bridge.Generation(), bridge.Stable(), replayMapFromLocal,
                replayTranslationRmse, bridge.RotationRmseDeg(),
                frame.frame_index, bridgeUpdate.accepted, replayScale);
        }

        if (!frame.update_eligible || !sameMap || !bridge.Stable() ||
            frame.observations.empty()) {
            continue;
        }
        ORB_SLAM3::LocalVisualFeatureObservationVector resolvedObservations;
        resolvedObservations.reserve(frame.observations.size());
        const Eigen::Vector3f cameraCenter =
            pose->camera_from_world.inverse().translation();
        for (const ORB_SLAM3::LocalVisualFeatureObservation& cached :
             frame.observations) {
            if (cached.track_id == ORB_SLAM3::kInvalidVisualTrackId) {
                ++report->missing_landmark_observations;
                continue;
            }
            const auto mapIt = input.usable_landmarks_by_map.find(frame.map_id);
            if (mapIt == input.usable_landmarks_by_map.end()) {
                ++report->geometry_rejected_observations;
                continue;
            }
            const auto pointIt = mapIt->second.find(cached.track_id);
            if (pointIt == mapIt->second.end()) {
                ++report->geometry_rejected_observations;
                continue;
            }
            ORB_SLAM3::LocalVisualFeatureObservation resolvedObservation =
                cached;
            resolvedObservation.local_position = pointIt->second.position;
            resolvedObservation.local_camera_center = cameraCenter;
            resolvedObservation.local_from_camera_rotation =
                pose->camera_from_world.inverse().rotationMatrix();
            resolvedObservation.has_camera_center = cameraCenter.allFinite();
            resolvedObservation.anchor_age_frames = bridge.FramesSinceAnchor();
            resolvedObservation.triangulation_observations =
                pointIt->second.observations;
            if (!resolvedObservation.local_position.allFinite() ||
                !resolvedObservation.has_camera_center) {
                ++report->missing_landmark_observations;
                continue;
            }
            resolvedObservations.push_back(std::move(resolvedObservation));
        }
        report->resolved_observations += resolvedObservations.size();
        primary->AddLocalObservations(resolvedObservations);
        if (alternate) alternate->AddLocalObservations(resolvedObservations);
    }

    report->anchor_translation_rmse_p50_m =
        MedianSample(anchorTranslationRmse);
    report->anchor_translation_rmse_max_m = anchorTranslationRmse.empty()
        ? 0.0f
        : *std::max_element(anchorTranslationRmse.begin(),
                            anchorTranslationRmse.end());
    report->anchor_rotation_rmse_p50_deg = MedianSample(anchorRotationRmse);
    report->anchor_rotation_rmse_max_deg = anchorRotationRmse.empty()
        ? 0.0f
        : *std::max_element(anchorRotationRmse.begin(),
                            anchorRotationRmse.end());
    report->final_bridge_stable = bridge.Stable();
    report->final_bridge_state = bridge.State();
    report->final_bridge_blocking_reason =
        FinalizedBridgeBlockingReason(bridge, anchorConfig);
    report->final_translation_rmse_m = bridge.TranslationRmseM();
    report->final_rotation_rmse_deg = bridge.RotationRmseDeg();
    report->final_scale_observable = bridge.ScaleObservable();
    report->final_scale_validated = bridge.ScaleValidated();
    report->final_estimated_scale = bridge.EstimatedScale();
    report->final_scale_mad = bridge.ScaleMad();
    report->final_similarity_fit_valid = bridge.SimilarityFitValid();
    report->final_similarity_scale = bridge.SimilarityScale();
    report->final_similarity_rmse_m = bridge.SimilarityRmseM();
    report->final_scale_pairs = bridge.ScalePairCount();
    if (error) error->clear();
    return true;
}

bool ResolveClosedGapUpdates(
    const FinalizedReplayInput& input,
    const DeferredUpdateFrameVector& frames,
    ORB_SLAM3::VisualFeatureObservationVector* output,
    ClosedGapUpdateReport* report,
    ClosedGapTrajectory* trajectory) {
    if (!output || !report) return false;
    output->clear();
    *report = ClosedGapUpdateReport();
    if (trajectory) {
        trajectory->clear();
        trajectory->reserve(frames.size());
        for (const DeferredUpdateFrame& frame : frames) {
            ClosedGapTrajectoryPose pose;
            pose.frame_index = frame.frame_index;
            pose.timestamp = frame.timestamp;
            pose.mode = frame.mode;
            pose.pose_source = frame.pose_source;
            pose.prior_accepted = frame.prior_accepted;
            pose.pose_valid = frame.selected_map_pose_valid;
            pose.pose_trusted = frame.trusted_map_pose;
            pose.pose_provisional = frame.selected_map_pose_valid &&
                !frame.trusted_map_pose;
            pose.map_update_eligible = frame.update_eligible;
            if (pose.pose_valid) {
                pose.camera_from_map = frame.selected_camera_from_map;
            }
            trajectory->push_back(std::move(pose));
        }
    }
    constexpr std::size_t kMinimumGapFrames = 3;
    constexpr std::size_t kMaximumGapFrames = 600;

    std::size_t index = 0;
    while (index < frames.size()) {
        if (!frames[index].closed_gap_candidate) {
            ++index;
            continue;
        }
        const std::size_t begin = index;
        while (index < frames.size() &&
               frames[index].closed_gap_candidate) {
            ++index;
        }
        const std::size_t end = index - 1;
        const std::size_t count = end - begin + 1;
        const bool bracketed = begin > 0 && index < frames.size() &&
            frames[begin - 1].trusted_map_pose &&
            frames[index].trusted_map_pose && frames[index].has_anchor;
        bool valid = bracketed && count >= kMinimumGapFrames &&
            count <= kMaximumGapFrames;
        std::vector<const ORB_SLAM3::FinalizedFramePose*> finalPoses;
        finalPoses.reserve(count + 1);
        if (valid) {
            for (std::size_t frameIndex = begin;
                 frameIndex <= index; ++frameIndex) {
                const ORB_SLAM3::FinalizedFramePose* pose =
                    FindFinalizedFramePose(
                        input.poses, frames[frameIndex].timestamp);
                if (!pose || pose->lost ||
                    pose->map_id != frames[begin - 1].map_id ||
                    frames[frameIndex].map_id != frames[begin - 1].map_id ||
                    frames[frameIndex].coordinate_revision !=
                        frames[begin - 1].coordinate_revision ||
                    frames[frameIndex].visual_recovery_epoch !=
                        frames[begin - 1].visual_recovery_epoch ||
                    !pose->camera_from_world.matrix().allFinite() ||
                    (frameIndex < index &&
                     (!frames[frameIndex].has_provisional_camera_from_map ||
                      frames[frameIndex].persistent_reference_invalidated))) {
                    valid = false;
                    break;
                }
                finalPoses.push_back(pose);
            }
        }
        if (!valid) {
            ++report->gaps_rejected;
            continue;
        }

        const ORB_SLAM3::FinalizedFramePose* startPose =
            FindFinalizedFramePose(
                input.poses, frames[begin - 1].timestamp);
        if (!startPose || startPose->lost ||
            startPose->map_id != frames[begin - 1].map_id ||
            !startPose->camera_from_world.matrix().allFinite()) {
            ++report->gaps_rejected;
            continue;
        }

        // Estimate the missing scale from the same start/end camera motion
        // used for the closure.  A short or degenerate baseline is rejected;
        // otherwise a noisy ratio would move every recovered landmark.
        const Eigen::Vector3f localStartCenter =
            startPose->camera_from_world.inverse().translation();
        const Eigen::Vector3f localEndCenter =
            finalPoses[count]->camera_from_world.inverse().translation();
        const Eigen::Vector3f mapStartCenter =
            frames[begin - 1].trusted_camera_from_map.inverse().translation();
        const Eigen::Vector3f mapEndCenter =
            frames[index].anchor.prior_camera_from_map.inverse().translation();
        const float localBaseline =
            (localEndCenter - localStartCenter).norm();
        const float mapBaseline = (mapEndCenter - mapStartCenter).norm();
        const float similarityScale = localBaseline > 0.5f &&
                std::isfinite(localBaseline) && std::isfinite(mapBaseline)
            ? mapBaseline / localBaseline : 0.0f;
        if (!std::isfinite(similarityScale) || similarityScale < 0.80f ||
            similarityScale > 1.25f) {
            ++report->gaps_rejected;
            continue;
        }
        const Sophus::SE3f startMapFromLocal =
            frames[begin - 1].trusted_camera_from_map.inverse() *
            startPose->camera_from_world;
        const Sophus::SE3f endMapFromLocalRigid =
            frames[index].anchor.prior_camera_from_map.inverse() *
            finalPoses[count]->camera_from_world;
        Eigen::Quaternionf startRotation(
            startMapFromLocal.rotationMatrix());
        Eigen::Quaternionf endRotation(
            endMapFromLocalRigid.rotationMatrix());
        if (startRotation.dot(endRotation) < 0.0f) {
            endRotation.coeffs() *= -1.0f;
        }
        startRotation.normalize();
        endRotation.normalize();
        const Eigen::Vector3f startTranslation = mapStartCenter -
            startRotation.toRotationMatrix() * localStartCenter;
        const Eigen::Vector3f endTranslation = mapEndCenter -
            similarityScale * endRotation.toRotationMatrix() * localEndCenter;
        if (!startTranslation.allFinite() || !endTranslation.allFinite()) {
            ++report->gaps_rejected;
            continue;
        }
        report->minimum_scale = report->gaps_accepted == 0
            ? similarityScale : std::min(report->minimum_scale,
                                         similarityScale);
        report->maximum_scale = std::max(report->maximum_scale,
                                         similarityScale);
        report->last_scale = similarityScale;

        ++report->gaps_accepted;
        report->frames_accepted += count;
        for (std::size_t offset = 0; offset < count; ++offset) {
            const DeferredUpdateFrame& frame = frames[begin + offset];
            const float ratio = static_cast<float>(offset + 1) /
                static_cast<float>(count + 1);
            const float frameScale = 1.0f + ratio * (similarityScale - 1.0f);
            const Eigen::Matrix3f mapFromLocalRotation =
                startRotation.slerp(ratio, endRotation).toRotationMatrix();
            const Eigen::Vector3f mapFromLocalTranslation =
                (1.0f - ratio) * startTranslation + ratio * endTranslation;
            const Eigen::Vector3f localCameraCenter =
                finalPoses[offset]->camera_from_world.inverse().translation();
            const Eigen::Vector3f cameraCenter = frameScale *
                mapFromLocalRotation * localCameraCenter +
                mapFromLocalTranslation;

            if (trajectory) {
                ClosedGapTrajectoryPose& corrected =
                    (*trajectory)[begin + offset];
                const Sophus::SE3f localFromCamera =
                    finalPoses[offset]->camera_from_world.inverse();
                const Sophus::SE3f mapFromCamera(
                    mapFromLocalRotation * localFromCamera.rotationMatrix(),
                    cameraCenter);
                corrected.camera_from_map = mapFromCamera.inverse();
                corrected.pose_valid =
                    corrected.camera_from_map.matrix().allFinite();
                corrected.pose_source = corrected.pose_valid
                    ? "slam_gap_refined" : "none";
                corrected.pose_trusted = false;
                corrected.pose_provisional = corrected.pose_valid;
                corrected.map_update_eligible = false;
                corrected.gap_refined = corrected.pose_valid;
                corrected.gap_correction_ratio = ratio;
            }

            for (const ORB_SLAM3::LocalVisualFeatureObservation& cached :
                 frame.observations) {
                if (cached.track_id == ORB_SLAM3::kInvalidVisualTrackId) {
                    ++report->observations_rejected;
                    continue;
                }
                const auto mapIt = input.usable_landmarks_by_map.find(frame.map_id);
                if (mapIt == input.usable_landmarks_by_map.end()) {
                    ++report->observations_rejected;
                    continue;
                }
                const auto point = mapIt->second.find(cached.track_id);
                if (point == mapIt->second.end()) {
                    ++report->observations_rejected;
                    continue;
                }
                ORB_SLAM3::VisualFeatureObservation resolved;
                resolved.position = frameScale * mapFromLocalRotation *
                    point->second.position + mapFromLocalTranslation;
                resolved.camera_center = cameraCenter;
                resolved.pixel = cached.pixel;
                resolved.map_from_camera_rotation =
                    mapFromLocalRotation *
                    finalPoses[offset]->camera_from_world.inverse().rotationMatrix();
                resolved.descriptor = cached.descriptor.clone();
                resolved.timestamp = cached.timestamp;
                resolved.frame_index = cached.frame_index;
                resolved.source_id = cached.source_id;
                resolved.observation_origin = static_cast<uint8_t>(
                    ORB_SLAM3::VisualObservationOrigin::CLOSED_SLAM_GAP);
                resolved.track_id = cached.track_id;
                resolved.anchor_age_frames = cached.anchor_age_frames;
                resolved.triangulation_observations =
                    point->second.observations;
                resolved.local_position_uncertainty_m =
                    cached.local_position_uncertainty_m;
                resolved.has_camera_center =
                    resolved.camera_center.allFinite();
                resolved.has_projection_geometry = cached.pixel.allFinite() &&
                    resolved.map_from_camera_rotation.allFinite();
                resolved.geometry_source = cached.geometry_source;
                if (!resolved.position.allFinite() ||
                    !resolved.has_camera_center ||
                    !resolved.has_projection_geometry) {
                    ++report->observations_rejected;
                    continue;
                }
                output->push_back(std::move(resolved));
                ++report->observations_resolved;
            }
        }
    }
    return true;
}

bool WriteClosedGapTrajectory(const std::string& path,
                              const ClosedGapTrajectory& trajectory,
                              std::string* error) {
    if (path.empty()) {
        if (error) error->clear();
        return true;
    }
    fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open closed-gap trajectory: " + path;
        return false;
    }
    stream << "frame_index,timestamp,mode,pose_source,prior_accepted,"
              "map_pose_valid,map_tx,map_ty,map_tz,map_qx,map_qy,map_qz,"
              "map_qw,map_pose_trusted,map_pose_provisional,"
              "map_update_eligible,gap_refined,gap_correction_ratio\n";
    stream << std::setprecision(12);
    std::size_t valid = 0;
    std::size_t refined = 0;
    for (const ClosedGapTrajectoryPose& pose : trajectory) {
        stream << pose.frame_index << "," << pose.timestamp << ","
               << CsvSafe(pose.mode) << "," << CsvSafe(pose.pose_source)
               << "," << (pose.prior_accepted ? 1 : 0)
               << "," << (pose.pose_valid ? 1 : 0);
        WritePose(stream, pose.camera_from_map, pose.pose_valid);
        stream << "," << (pose.pose_trusted ? 1 : 0)
               << "," << (pose.pose_provisional ? 1 : 0)
               << "," << (pose.map_update_eligible ? 1 : 0)
               << "," << (pose.gap_refined ? 1 : 0)
               << "," << pose.gap_correction_ratio << "\n";
        valid += pose.pose_valid ? 1u : 0u;
        refined += pose.gap_refined ? 1u : 0u;
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing closed-gap trajectory: " + path;
        return false;
    }
    std::cout << "[visual-localization] closed-gap trajectory written: "
              << path << " valid=" << valid << "/" << trajectory.size()
              << " refined=" << refined << std::endl;
    if (error) error->clear();
    return true;
}

bool WriteRetroactiveSubmapRegistration(
    const std::string& path,
    const ORB_SLAM3::RetroactiveSubmapResult& result,
    std::string* error) {
    if (path.empty()) {
        if (error) error->clear();
        return true;
    }
    fs::path output(path);
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open retroactive registration output: " + path;
        return false;
    }
    stream << "record_type,segment_id,frame_slot,frame_index,status,resolved,"
              "map_id,coordinate_revision,visual_recovery_epoch,bridge_generation,"
              "first_frame_index,last_frame_index,anchor_matches,edge_matches,"
              "inliers,inlier_ratio,rmse_m,spatial_span_m,cycle_error_m,"
              "cycle_rotation_deg,propagation_hops,tx,ty,tz,scale,reason,"
              "segment_scale,segment_consensus_accepted,"
              "segment_consensus_reason,pnp_hypothesis_valid,pnp_tentative,"
              "pnp_rejection_reason,pnp_tx,pnp_ty,pnp_tz,"
              "exact_pose_consensus_accepted,pnp_consensus_support,"
              "pnp_consensus_unique_features,"
              "pnp_consensus_medoid_feature_jaccard,"
              "pnp_positive_depth_ratio,pnp_rmse_px,pnp_spatial_coverage,"
              "pnp_inlier_feature_count,pnp_segment_audit_reason,"
              "pnp_qx,pnp_qy,pnp_qz,pnp_qw\n";
    stream << std::setprecision(12);
    for (const auto& transform : result.transforms) {
        const auto& segment = transform.segment;
        stream << "segment," << segment.segment_id << ",,,"
               << CsvSafe(ORB_SLAM3::RetroactiveSegmentStatusName(transform.status)) << ","
               << (transform.status != ORB_SLAM3::RetroactiveSegmentStatus::UNRESOLVED ? 1 : 0)
               << "," << segment.map_id << "," << segment.coordinate_revision
               << "," << segment.visual_recovery_epoch << "," << segment.bridge_generation
               << "," << segment.first_frame_index << "," << segment.last_frame_index
               << "," << transform.anchor_matches << "," << transform.edge_matches
               << "," << transform.inliers << "," << transform.inlier_ratio
               << "," << transform.rmse_m << "," << transform.spatial_span_m
               << "," << transform.cycle_error_m << "," << transform.cycle_rotation_deg
               << "," << transform.propagation_hops << ","
               << transform.map_from_segment.translation.x() << ","
               << transform.map_from_segment.translation.y() << ","
               << transform.map_from_segment.translation.z() << ","
               << transform.map_from_segment.scale << "," << CsvSafe(transform.reason)
               << ",,,,,,,,,,,,,,,,,,,,,,\n";
    }
    for (const auto& pose : result.poses) {
        stream << "frame," << pose.segment_id << "," << pose.frame_slot << ","
               << pose.frame_index << "," << CsvSafe(pose.reason) << ","
               << (pose.resolved ? 1 : 0);
        // Leave columns 7 through 21 blank, then add the delimiter that
        // places the camera centre in column 22 (tx).
        for (int field = 7; field <= 22; ++field) stream << ",";
        // Export the camera centre (map_from_camera translation), matching
        // the GT and finalized SLAM trajectory conventions.  The stored
        // pose itself remains camera_from_map.
        const Eigen::Vector3f cameraCenter = pose.resolved
            ? pose.camera_from_map.inverse().translation()
            : Eigen::Vector3f::Zero();
        stream << cameraCenter.x()
               << ","
               << cameraCenter.y()
               << ","
               << cameraCenter.z()
               << "," << pose.map_from_local.scale << "," << CsvSafe(pose.reason)
               << ",,,,,,,,,,,,,,,,,,,,,,\n";
    }
    // Historical frame candidates are emitted in the same diagnostics file
    // so the accepted unary measurements can be audited against the segment
    // solution that consumed them.
    for (const auto& candidate : result.historical_candidates) {
        const char* status = candidate.accepted
            ? (candidate.pnp_tentative ? "confirmed_tentative" : "accepted")
            : (candidate.pnp_tentative ? "tentative" : "rejected");
        stream << "historical,," << candidate.frame_slot << ","
               << candidate.frame_index << ","
               << CsvSafe(status)
               << "," << (candidate.accepted ? 1 : 0) << ","
               << candidate.map_id << "," << candidate.coordinate_revision
               << "," << candidate.visual_recovery_epoch << ","
               << candidate.bridge_generation
               // first/last frame index are segment-only fields.  A
               // historical candidate supplies descriptor matches as the
               // unary anchor count; edge_matches remains empty.
               << ",,," << candidate.descriptor_matches << ",,"
               << candidate.inliers << "," << candidate.inlier_ratio
               << "," << candidate.rmse_m << ","
               << candidate.spatial_span_m << ",,," << -1 << ","
               << candidate.map_from_local.translation.x() << ","
               << candidate.map_from_local.translation.y() << ","
               << candidate.map_from_local.translation.z() << ","
               << candidate.map_from_local.scale << ","
               << CsvSafe(candidate.reason) << ","
               << candidate.segment_scale << ","
               << (candidate.segment_consensus_accepted ? 1 : 0) << ","
               << CsvSafe(candidate.segment_consensus_reason) << ","
               << (candidate.pnp_hypothesis_valid ? 1 : 0) << ","
               << (candidate.pnp_tentative ? 1 : 0) << ","
               << CsvSafe(candidate.pnp_rejection_reason);
        if (candidate.pnp_hypothesis_valid) {
            stream << "," << candidate.pnp_map_from_local.translation.x()
                   << "," << candidate.pnp_map_from_local.translation.y()
                   << "," << candidate.pnp_map_from_local.translation.z();
        } else {
            stream << ",nan,nan,nan";
        }
        const Eigen::Quaternionf pnpRotation(
            candidate.pnp_map_from_local.rotation);
        stream << "," << (candidate.exact_pose_consensus_accepted ? 1 : 0)
               << "," << candidate.pnp_consensus_support
               << "," << candidate.pnp_consensus_unique_features
               << "," << candidate.pnp_consensus_medoid_feature_jaccard
               << "," << candidate.pnp_positive_depth_ratio
               << "," << candidate.pnp_rmse_px
               << "," << candidate.pnp_spatial_coverage
               << "," << candidate.pnp_inlier_feature_indices.size()
               << "," << CsvSafe(candidate.pnp_segment_audit_reason);
        if (candidate.pnp_hypothesis_valid) {
            stream << "," << pnpRotation.x() << "," << pnpRotation.y()
                   << "," << pnpRotation.z() << "," << pnpRotation.w();
        } else {
            stream << ",nan,nan,nan,nan";
        }
        stream << "\n";
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing retroactive registration output: " + path;
        return false;
    }
    if (error) error->clear();
    return true;
}

bool WriteRetroactiveGlobalTrajectory(
    const std::string& path,
    const ORB_SLAM3::ExplorationSubmap& archive,
    const ORB_SLAM3::RetroactiveSubmapResult& result,
    std::string* error) {
    if (path.empty()) {
        if (error) error->clear();
        return true;
    }
    fs::path output(path);
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open retroactive global trajectory: " + path;
        return false;
    }
    stream << "frame_index,timestamp,segment_id,resolved,stable_anchor,"
              "map_tx,map_ty,map_tz,map_qx,map_qy,map_qz,map_qw,scale,reason,"
              "map_pose_valid,map_pose_trusted,map_pose_provisional,"
              "map_update_eligible,historical_pnp_consensus,absolute_anchor\n";
    stream << std::setprecision(12);
    const std::size_t count = std::min(archive.Frames().size(),
                                       result.poses.size());
    std::size_t resolved = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const auto& frame = archive.Frames()[index];
        const auto& pose = result.poses[index];
        stream << frame.frame_index << "," << frame.timestamp << ","
               << pose.segment_id << "," << (pose.resolved ? 1 : 0) << ","
               << (pose.stable_anchor && frame.bridge_stable ? 1 : 0);
        WritePose(stream, pose.camera_from_map, pose.resolved);
        // Coordinate recovery alone does not certify localization accuracy
        // or grant permission to update the persistent map. Preserve quality
        // flags alongside the single final trajectory, including every gap.
        const bool trusted = pose.resolved && pose.stable_anchor;
        const bool updateEligible = pose.resolved &&
            frame.map_update_eligible &&
            pose.reason.find("temporal_") == std::string::npos &&
            pose.reason.find("provisional_") == std::string::npos;
        stream << "," << pose.map_from_local.scale << ","
               << CsvSafe(pose.reason)
               << "," << (pose.resolved ? 1 : 0)
               << "," << (trusted ? 1 : 0)
               << "," << (pose.resolved && !trusted ? 1 : 0)
               << "," << (updateEligible ? 1 : 0)
               << "," << (pose.historical_pnp_consensus ? 1 : 0)
               << "," << (pose.stable_anchor ? 1 : 0) << "\n";
        resolved += pose.resolved ? 1u : 0u;
    }
    if (!stream.good()) {
        if (error) *error = "failed while writing retroactive global trajectory: " + path;
        return false;
    }
    std::cout << "[visual-localization] retroactive global trajectory written: "
              << path << " resolved=" << resolved << "/" << count << std::endl;
    if (error) error->clear();
    return true;
}

std::string CsvSafe(const std::string& value) {
    std::string result = value;
    std::replace(result.begin(), result.end(), ',', '|');
    return result.empty() ? "none" : result;
}

struct LocalizationAbArm {
    LocalizationAbMapSpec spec;
    std::unique_ptr<ORB_SLAM3::VisualFeatureMap> feature_map;
    ORB_SLAM3::VisualCameraModel camera;
    std::unique_ptr<ORB_SLAM3::VisualKeyframeIndex> keyframe_index;
    bool keyframe_index_loaded = false;
    std::unique_ptr<ORB_SLAM3::VisualLocalizer> localizer;
    int solved_frames = 0;
    int accepted_frames = 0;
};

struct ReferenceFirstFallbackArm {
    LocalizationAbMapSpec spec;
    std::unique_ptr<ORB_SLAM3::VisualFeatureMap> feature_map;
    ORB_SLAM3::VisualCameraModel camera;
    std::unique_ptr<ORB_SLAM3::VisualKeyframeIndex> keyframe_index;
    std::unique_ptr<ORB_SLAM3::VisualLocalizer> localizer;
    int attempted_frames = 0;
    int solved_frames = 0;
    int accepted_frames = 0;
};

// ExtractQueryFeatures() is shared by all localization arms.  When it fails,
// there is no map-specific localization attempt to make: passing the empty
// query on to LocalizePrepared() would report an incidental
// "invalid_image_resolution_or_type" (the prepared query has zero dimensions)
// instead of the actual extraction failure.  Keep a normal result row for
// each arm, but make the reason and feature count describe the shared query
// failure.  The CSV map_label/map_role fields still identify which arm the row
// belongs to.
ORB_SLAM3::VisualLocalizationResult MakeQueryExtractionFailureResult(
    const ORB_SLAM3::VisualQueryFeatures& query,
    const std::string& extractionError) {
    ORB_SLAM3::VisualLocalizationResult result;
    result.feature_count = static_cast<int>(query.keypoints.size());
    result.rejection_reason = extractionError.empty()
        ? "no_query_features" : extractionError;
    return result;
}

void WriteLocalizationAbHeader(std::ostream& stream) {
    stream
        << "frame_index,timestamp,map_label,map_role,map_path,map_features,"
           "indexed_feature_count,appended_boundary_known,solved,accepted,"
           "features,descriptor_matches,relaxed_reverse_ratio_attempted,"
           "relaxed_reverse_ratio_used,relaxed_reverse_ratio_matches,"
           "relaxed_reverse_ratio_inliers,relaxed_reverse_ratio_solved,"
           "relaxed_reverse_ratio_inlier_ratio,"
           "relaxed_reverse_ratio_reprojection_rmse_px,"
           "relaxed_reverse_ratio_spatial_coverage,"
           "relaxed_reverse_ratio_positive_depth_ratio,"
           "relaxed_reverse_ratio_image_grid_cells,"
           "relaxed_reverse_ratio_rejection_reason,"
           "appended_landmark_matches,inliers,"
           "appended_landmark_inliers,inlier_ratio,reprojection_rmse_px,"
           "spatial_coverage,positive_depth_ratio,projection_attempted,"
           "projection_used,projected_landmarks,projection_matches,"
           "projection_pose_jump_rejected,projection_translation_correction_m,"
           "projection_rotation_correction_deg,"
           "rejection_reason,"
           "map_pose_valid,map_tx,map_ty,map_tz,map_qx,map_qy,map_qz,map_qw,"
           "retrieval_candidates,retrieval_fallback_exhaustive,"
           "keyframe_retrieval_attempted,keyframe_retrieval_candidates,"
           "keyframe_retrieval_selected_keyframes,"
           "keyframe_retrieval_fallback_landmark,"
           "keyframe_appended_landmarks_considered,"
           "keyframe_appended_landmarks_voted,"
           "keyframe_appended_landmarks_selected,"
           "keyframe_route_records_considered,"
           "keyframe_route_records_with_votes,"
           "keyframe_route_records_selected,"
           "keyframe_appended_landmarks_keyframe_proposed,"
           "keyframe_appended_landmarks_direct_proposed,"
           "localization_time_ms,quality_weighting_used,quality_weight_min,"
           "quality_weight_max,quality_weight_mean,weighted_inlier_score,"
           "weighted_refinement_iterations,pose_information_valid,"
           "pose_translation_sigma_m,pose_rotation_sigma_rad\n";
}

struct TrackingFactorReportGroup
{
    const char* name;
    bool pixels;
    bool auxiliaryGradient;
};

const TrackingFactorReportGroup kTrackingFactorReportGroups[] = {
    {"map_visual", true, false},
    {"local_visual", true, false},
    {"external_pose_prior", false, false},
    {"inertial", false, true},
    {"bias_random_walk", false, true},
    {"marginalized_prior", false, true}};

std::vector<const ORB_SLAM3::TrackingFactorDiagnostics*>
TrackingFactorReportDiagnostics(
    const ORB_SLAM3::GlobalMapOptimizationStats& stats)
{
    return {&stats.map_visual_factors, &stats.local_visual_factors,
            &stats.external_pose_prior_factors,
            &stats.inertial_factors, &stats.bias_random_walk_factors,
            &stats.marginalized_prior_factors};
}

void WriteTrackingFactorReportHeader(std::ostream& stream)
{
    for(const TrackingFactorReportGroup& group :
        kTrackingFactorReportGroups)
    {
        stream << ",factor_" << group.name << "_edges"
               << ",factor_" << group.name << "_dof"
               << ",factor_" << group.name << "_active_after"
               << ",factor_" << group.name << "_chi2_per_dof_before"
               << ",factor_" << group.name << "_chi2_per_dof_after"
               << ",factor_" << group.name << "_robust_cost_per_dof_before"
               << ",factor_" << group.name << "_robust_cost_per_dof_after"
               << ",factor_" << group.name << "_pose_gradient_norm_before"
               << ",factor_" << group.name << "_pose_gradient_norm_after";
        if(group.pixels)
            stream << ",factor_" << group.name << "_pixel_rmse_before"
                   << ",factor_" << group.name << "_pixel_rmse_after";
        if(group.auxiliaryGradient)
            stream << ",factor_" << group.name
                   << "_auxiliary_gradient_norm_before"
                   << ",factor_" << group.name
                   << "_auxiliary_gradient_norm_after";
    }
    stream << ",factor_map_local_gradient_cosine_before"
           << ",factor_map_local_gradient_cosine_after"
           << ",factor_map_inertial_gradient_cosine_before"
           << ",factor_map_inertial_gradient_cosine_after";
}

void WriteTrackingFactorReportValues(
    std::ostream& stream,
    const ORB_SLAM3::GlobalMapOptimizationStats& stats)
{
    const auto diagnostics = TrackingFactorReportDiagnostics(stats);
    for(std::size_t index = 0;
        index < diagnostics.size(); ++index)
    {
        const ORB_SLAM3::TrackingFactorSnapshot& before =
            diagnostics[index]->before;
        const ORB_SLAM3::TrackingFactorSnapshot& after =
            diagnostics[index]->after;
        const TrackingFactorReportGroup& group =
            kTrackingFactorReportGroups[index];
        stream << "," << before.edges
               << "," << before.degrees_of_freedom
               << "," << after.active_edges
               << "," << before.chi2_per_dof
               << "," << after.chi2_per_dof
               << "," << before.robust_cost_per_dof
               << "," << after.robust_cost_per_dof
               << "," << before.pose_gradient_norm
               << "," << after.pose_gradient_norm;
        if(group.pixels)
            stream << "," << before.pixel_rmse
                   << "," << after.pixel_rmse;
        if(group.auxiliaryGradient)
            stream << "," << before.auxiliary_gradient_norm
                   << "," << after.auxiliary_gradient_norm;
    }
    stream << "," << stats.map_local_gradient_cosine_before
           << "," << stats.map_local_gradient_cosine_after
           << "," << stats.map_inertial_gradient_cosine_before
           << "," << stats.map_inertial_gradient_cosine_after;
}

void WriteLocalizationAbRow(
    std::ostream& stream, int frameIndex, double timestamp,
    const std::string& label, const char* role, const std::string& mapPath,
    std::size_t mapFeatures,
    const ORB_SLAM3::VisualLocalizationResult& result,
    double localizationTimeMs) {
    stream << frameIndex << "," << std::setprecision(9) << timestamp
           << "," << CsvSafe(label) << "," << role
           << "," << CsvSafe(mapPath) << "," << mapFeatures
           << "," << result.indexed_feature_count
           << "," << (result.appended_landmark_boundary_known ? 1 : 0)
           << "," << (result.solved ? 1 : 0)
           << "," << (result.accepted ? 1 : 0)
           << "," << result.feature_count
           << "," << result.descriptor_matches
           << "," << (result.relaxed_reverse_ratio_attempted ? 1 : 0)
           << "," << (result.relaxed_reverse_ratio_used ? 1 : 0)
           << "," << result.relaxed_reverse_ratio_descriptor_matches
           << "," << result.relaxed_reverse_ratio_inliers
           << "," << (result.relaxed_reverse_ratio_solved ? 1 : 0)
           << "," << result.relaxed_reverse_ratio_inlier_ratio
           << "," << result.relaxed_reverse_ratio_reprojection_rmse
           << "," << result.relaxed_reverse_ratio_spatial_coverage
           << "," << result.relaxed_reverse_ratio_positive_depth_ratio
           << "," << result.relaxed_reverse_ratio_image_grid_cells
           << "," << CsvSafe(result.relaxed_reverse_ratio_rejection_reason)
           << "," << result.appended_landmark_matches
           << "," << result.inliers
           << "," << result.appended_landmark_inliers
           << "," << result.inlier_ratio
           << "," << result.reprojection_rmse
           << "," << result.spatial_coverage
           << "," << result.positive_depth_ratio
           << "," << (result.projection_tracking_attempted ? 1 : 0)
           << "," << (result.projection_tracking_used ? 1 : 0)
           << "," << result.projected_landmarks
           << "," << result.projection_matches
           << "," << (result.projection_pose_jump_rejected ? 1 : 0)
           << "," << result.projection_translation_correction_m
           << "," << result.projection_rotation_correction_deg
           << "," << CsvSafe(result.rejection_reason)
           << "," << (result.accepted ? 1 : 0);
    WritePose(stream, result.T_camera_map, result.accepted);
    stream << "," << result.retrieval_candidates
           << "," << (result.retrieval_fallback_exhaustive ? 1 : 0)
           << "," << (result.keyframe_retrieval_attempted ? 1 : 0)
           << "," << result.keyframe_retrieval_candidates
           << "," << result.keyframe_retrieval_selected_keyframes
           << "," << (result.keyframe_retrieval_fallback_landmark ? 1 : 0)
           << "," << result.keyframe_appended_landmarks_considered
           << "," << result.keyframe_appended_landmarks_voted
           << "," << result.keyframe_appended_landmarks_selected
           << "," << result.keyframe_route_records_considered
           << "," << result.keyframe_route_records_with_votes
           << "," << result.keyframe_route_records_selected
           << "," << result.keyframe_appended_landmarks_keyframe_proposed
           << "," << result.keyframe_appended_landmarks_direct_proposed
           << "," << localizationTimeMs
           << "," << (result.quality_weighting_used ? 1 : 0)
           << "," << result.quality_weight_min
           << "," << result.quality_weight_max
           << "," << result.quality_weight_mean
           << "," << result.weighted_inlier_score
           << "," << result.weighted_refinement_iterations
           << "," << (result.pose_information_valid ? 1 : 0)
           << "," << result.pose_translation_sigma_m
           << "," << result.pose_rotation_sigma_rad << "\n";
}

void WritePnPMatchHeader(std::ostream& stream) {
    stream << "frame_index,map_label,query_feature_index,feature_index,"
              "appended,inlier,descriptor_distance,reprojection_error_px,u,v\n";
}

void WritePnPMatchRows(
    std::ostream& stream, int frameIndex, const std::string& mapLabel,
    const ORB_SLAM3::VisualLocalizationResult& result) {
    for (const ORB_SLAM3::VisualPnPMatchDiagnostic& match :
         result.pnp_match_diagnostics) {
        stream << frameIndex << "," << CsvSafe(mapLabel)
               << "," << match.query_feature_index
               << "," << match.feature_index
               << "," << match.appended
               << "," << (match.inlier ? 1 : 0)
               << "," << match.descriptor_distance
               << "," << match.reprojection_error_px
               << "," << match.u
               << "," << match.v << "\n";
    }
}

void WritePnPPoseHeader(std::ostream& stream) {
    stream << "frame_index,timestamp,map_label,selected_prior_label,selected,selected_usable,"
              "solved,accepted,information_valid,native_snapshot_valid,native_frame_id,"
              "local_map_id,coordinate_revision,recovery_epoch,inliers,reprojection_rmse_px,"
              "translation_sigma_m,rotation_sigma_rad,qx,qy,qz,qw";
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            stream << ",Tcw_" << row << column;
    // The actual VisualLocalizer covariance is already in the world right
    // tangent ordered [rotation,translation], including its cross blocks.
    for (int row = 0; row < 6; ++row)
        for (int column = 0; column < 6; ++column)
            stream << ",cov_right_world_rt_" << row << column;
    stream << '\n';
}

void WritePnPPoseRow(
    std::ostream& stream, int frameIndex, double timestamp,
    const std::string& mapLabel, const std::string& selectedPriorLabel,
    bool selected, bool selectedUsable,
    const ORB_SLAM3::TrackingFrameSnapshot& snapshot,
    const ORB_SLAM3::VisualLocalizationResult& result) {
    if (!result.solved) return;
    const Eigen::Quaternionf& quaternion = result.T_camera_map.unit_quaternion();
    stream << frameIndex << ',' << timestamp << ',' << CsvSafe(mapLabel) << ','
           << CsvSafe(selectedPriorLabel) << ',' << (selected ? 1 : 0) << ','
           << (selected && selectedUsable ? 1 : 0) << ',' << (result.solved ? 1 : 0) << ','
           << (result.accepted ? 1 : 0) << ',' << (result.pose_information_valid ? 1 : 0) << ','
           << (snapshot.valid ? 1 : 0) << ',' << snapshot.frame_id << ',' << snapshot.map_id << ','
           << snapshot.coordinate_revision << ',' << snapshot.visual_recovery_epoch << ','
           << result.inliers << ',' << result.reprojection_rmse << ','
           << result.pose_translation_sigma_m << ',' << result.pose_rotation_sigma_rad << ','
           << quaternion.x() << ',' << quaternion.y() << ',' << quaternion.z() << ',' << quaternion.w();
    const Eigen::Matrix4f pose = result.T_camera_map.matrix();
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            stream << ',' << pose(row,column);
    for (int row = 0; row < 6; ++row)
        for (int column = 0; column < 6; ++column)
            stream << ',' << result.pose_covariance(row,column);
    stream << '\n';
}

// Keep source identity stable across query processes. A route/input path is
// a useful source boundary for lifecycle statistics, while the nonzero hash
// avoids colliding with the initial reference-map source (ID 0).
uint32_t LifecycleSourceId(const std::string& inputPath) {
    const char* recordedSource = std::getenv("ROOM_MAPPING_SOURCE_ID_PATH");
    const std::string& source = recordedSource && recordedSource[0]
        ? std::string(recordedSource) : inputPath;
    uint32_t hash = 2166136261u;
    for (const unsigned char value : source) {
        hash ^= static_cast<uint32_t>(value);
        hash *= 16777619u;
    }
    return hash == 0u ? 1u : hash;
}

ORB_SLAM3::VisualLocalizationConfig MakeLocalizerConfig(
    const RuntimeSettings& settings, const CommandOptions& options) {
    ORB_SLAM3::VisualLocalizationConfig config = GlobalPriorQualityPolicy();
    config.orb_features = settings.orb_features;
    config.orb_scale_factor = settings.orb_scale_factor;
    config.orb_levels = settings.orb_levels;
    config.orb_initial_fast_threshold = settings.orb_initial_fast_threshold;
    config.orb_minimum_fast_threshold = settings.orb_minimum_fast_threshold;
    config.minimum_inliers = options.minimum_inliers;
    const char* updateProfile = std::getenv("ROOM_MAPPING_RELAXED_UPDATE_PROFILE");
    config.exclude_unverified_appended_descriptors = options.relaxed_update_profile ||
        (updateProfile && (std::string(updateProfile) == "1" ||
                           std::string(updateProfile) == "true" ||
                           std::string(updateProfile) == "TRUE"));
    // Keep the geometric acceptance gates unchanged while allowing a
    // diagnostic/runtime override for difficult correspondence sets where
    // the default RANSAC budget may not sample a valid minimal subset.
    config.ransac_iterations = std::max(
        20, std::min(10000, EnvironmentInt(
            "ROOM_MAPPING_LOCALIZATION_RANSAC_ITERATIONS",
            config.ransac_iterations)));
    config.projection_tracking_enabled = options.projection_tracking;
    config.projection_search_radius_px =
        options.projection_search_radius_px;
    // Keep projection-guided recovery local: reject only a projection PnP
    // correction that jumps beyond the same per-frame bounds used to detect
    // discontinuous SLAM motion.  Global PnP localization remains unrestricted
    // so it can relocalize after a tracking outage.
    config.projection_max_translation_correction_m =
        options.slam_max_frame_translation_jump_m;
    config.projection_max_rotation_correction_deg =
        options.slam_max_frame_rotation_jump_deg;
    const char* value = std::getenv("ROOM_MAPPING_LOCALIZATION_MAX_HAMMING");
    if (value && value[0] != '\0') {
        try { config.max_hamming_distance = std::stoi(value); } catch (...) {}
    }
    value = std::getenv("ROOM_MAPPING_LOCALIZATION_RATIO");
    if (value && value[0] != '\0') {
        try { config.descriptor_ratio = std::stof(value); } catch (...) {}
    }
    value = std::getenv(
        "ROOM_MAPPING_RELAXED_REVERSE_RATIO_FALLBACK");
    if (value && value[0] != '\0') {
        try {
            config.relaxed_reverse_ratio_fallback =
                std::stoi(value) != 0;
        } catch (...) {}
    }
    value = std::getenv("ROOM_MAPPING_RELAXED_REVERSE_RATIO");
    if (value && value[0] != '\0') {
        try {
            config.relaxed_reverse_descriptor_ratio = std::stof(value);
        } catch (...) {}
    }
    value = std::getenv("ROOM_MAPPING_LOCALIZATION_MIN_INLIER_RATIO");
    if (value && value[0] != '\0') {
        try { config.minimum_inlier_ratio = std::stof(value); } catch (...) {}
    }
    value = std::getenv("ROOM_MAPPING_LOCALIZATION_MAX_RMSE");
    if (value && value[0] != '\0') {
        try { config.maximum_reprojection_rmse = std::stof(value); } catch (...) {}
    }
    value = std::getenv("ROOM_MAPPING_LOCALIZATION_MIN_COVERAGE");
    if (value && value[0] != '\0') {
        try { config.minimum_spatial_coverage = std::stof(value); } catch (...) {}
    }
    value = std::getenv("ROOM_MAPPING_LOCALIZATION_MIN_REFERENCE_INLIERS");
    if (value && value[0] != '\0') {
        try {
            config.minimum_reference_inliers_for_update = std::stoi(value);
        } catch (...) {}
    }
    config.retrieval.enabled = options.global_retrieval;
    config.retrieval.top_k_per_query = options.retrieval_top_k;
    config.retrieval.maximum_candidates = options.retrieval_max_candidates;
    config.retrieval.minimum_candidates = options.retrieval_min_candidates;
    config.retrieval.allow_keyframe_candidates_with_appearance_bank =
        EnvironmentInt("ROOM_MAPPING_KEYFRAME_BANK_PROPOSAL", 1) != 0;
    config.retrieval.independent_keyframe_hypotheses =
        EnvironmentInt("ROOM_MAPPING_INDEPENDENT_KEYFRAME_HYPOTHESES", 1) != 0;
    config.retrieval.maximum_hamming_distance = options.retrieval_max_hamming;
    config.retrieval.use_persistent_keyframes = options.keyframe_index;
    config.retrieval.top_keyframes = options.keyframe_top_k;
    config.retrieval.supplement_route_records =
        options.keyframe_route_supplement;
    config.retrieval.use_keyframe_coarse_index =
        options.keyframe_coarse_index;
    config.retrieval.keyframe_coarse_search_neighbours =
        options.keyframe_coarse_search_neighbours;
    config.retrieval.keyframe_coarse_max_query_descriptors =
        options.keyframe_coarse_max_query_descriptors;
    config.retrieval.keyframe_coarse_max_candidates =
        options.keyframe_coarse_max_candidates;
    config.lifecycle_require_nearby_keypoint =
        options.lifecycle_nearby_keypoint_gate;
    config.lifecycle_keypoint_radius_px = options.lifecycle_keypoint_radius_px;
    config.lifecycle_max_descriptor_distance =
        options.lifecycle_max_descriptor_distance;
    config.lifecycle_occlusion_tolerance_m =
        options.lifecycle_occlusion_tolerance_m;
    config.record_lifecycle_evidence = options.lifecycle_updates;
    config.record_pnp_match_diagnostics = !options.pnp_match_report.empty();
    config.enable_depth_gate = options.depth_gate;
    return config;
}

bool RunBuild(const std::string& vocabularyPath,
              const std::string& settingsPath,
              const std::string& inputPath,
              const std::string& featureMapPath,
              const CommandOptions& options,
              bool groundTruthMapBuild) {
    std::string error;
    if (groundTruthMapBuild && options.gt_poses.empty()) {
        std::cerr << "[visual-localization] build-gt requires --gt-poses"
                  << std::endl;
        return false;
    }
    if (groundTruthMapBuild && !options.depth.empty()) {
        std::cerr << "[visual-localization] build-gt supports monocular RGB "
                     "only; --rgbd is not allowed"
                  << std::endl;
        return false;
    }
    if (!options.landmark_geometry_ab_output.empty() &&
        options.landmark_geometry_ab_output == featureMapPath) {
        std::cerr << "[visual-localization] "
                     "--landmark-geometry-ab-output must differ from the "
                     "primary feature-map path" << std::endl;
        return false;
    }
    if (!options.landmark_geometry_strict_output.empty() &&
        (options.landmark_geometry_strict_output == featureMapPath ||
         options.landmark_geometry_strict_output ==
             options.landmark_geometry_ab_output)) {
        std::cerr << "[visual-localization] "
                     "--landmark-geometry-strict-output must differ from "
                     "the primary and A/B feature-map paths" << std::endl;
        return false;
    }
    if (!options.landmark_geometry_strict_diagnostics.empty() &&
        options.landmark_geometry_strict_output.empty()) {
        std::cerr << "[visual-localization] "
                     "--landmark-geometry-strict-diagnostics requires "
                     "--landmark-geometry-strict-output" << std::endl;
        return false;
    }
    const std::string primaryKeyframeIndexPath =
        options.keyframe_index_path.empty()
            ? DefaultKeyframeIndexPath(featureMapPath)
            : options.keyframe_index_path;
    const std::string shadowKeyframeIndexPath =
        options.landmark_geometry_ab_output.empty()
            ? std::string()
            : DefaultKeyframeIndexPath(
                  options.landmark_geometry_ab_output);
    const std::string strictKeyframeIndexPath =
        options.landmark_geometry_strict_output.empty()
            ? std::string()
            : DefaultKeyframeIndexPath(
                  options.landmark_geometry_strict_output);
    std::vector<std::pair<std::string, std::string>> outputs;
    if (groundTruthMapBuild) {
        const std::string groundTruthReportPath =
            options.gt_map_report.empty()
                ? featureMapPath + ".gt-map.csv"
                : options.gt_map_report;
        outputs = {
            {"feature map", featureMapPath},
            {options.keyframe_index ? "keyframe index" :
                                      "stale keyframe-index removal",
             primaryKeyframeIndexPath},
            {"ground-truth map report", groundTruthReportPath}};
    } else {
        outputs.emplace_back("feature map", featureMapPath);
        if (options.keyframe_index) {
            outputs.emplace_back("keyframe index",
                                 primaryKeyframeIndexPath);
        }
        if (!options.landmark_geometry_diagnostics.empty()) {
            outputs.emplace_back("landmark geometry diagnostics",
                                 options.landmark_geometry_diagnostics);
        }
        if (!options.landmark_geometry_strict_output.empty()) {
            outputs.emplace_back("strict feature map",
                                 options.landmark_geometry_strict_output);
            if (options.keyframe_index) {
                outputs.emplace_back("strict keyframe index",
                                     strictKeyframeIndexPath);
            }
        }
        if (!options.landmark_geometry_strict_diagnostics.empty()) {
            outputs.emplace_back("strict landmark geometry diagnostics",
                                 options.landmark_geometry_strict_diagnostics);
        }
        if (!options.landmark_geometry_ab_output.empty()) {
            outputs.emplace_back("shadow feature map",
                                 options.landmark_geometry_ab_output);
            if (options.keyframe_index) {
                outputs.emplace_back("shadow keyframe index",
                                     shadowKeyframeIndexPath);
            }
        }
        if (options.gt_poses_provided) {
            outputs.emplace_back(
                "Sim(3) report",
                options.gt_report.empty()
                    ? featureMapPath + ".sim3.txt"
                    : options.gt_report);
        }
    }
    if (!options.slam_trajectory_output.empty()) {
        outputs.emplace_back("SLAM trajectory",
                             options.slam_trajectory_output);
    }
    if (!options.atlas_output.empty()) {
        outputs.emplace_back("ORB-SLAM Atlas",
                             AtlasArtifactPath(options.atlas_output));
    }
    const std::vector<std::pair<std::string, std::string>> inputs{
        {"vocabulary", vocabularyPath},
        {"settings", settingsPath},
        {"RGB", inputPath},
        {"depth", options.depth},
        {"timestamps", options.timestamps},
        {"IMU", options.imu},
        {"ground-truth poses", options.gt_poses},
        {"Atlas load", options.atlas_load}};
    if (!CheckOutputTargetsAreNotDirectories(outputs, &error) ||
        !CheckDistinctOutputPaths(outputs, &error) ||
        !CheckOutputInputPathCollisions(outputs, inputs, &error) ||
        !CheckOutputsOutsideInputDirectories(outputs, inputs, &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }
    if (options.keyframe_index && !shadowKeyframeIndexPath.empty() &&
        primaryKeyframeIndexPath == shadowKeyframeIndexPath) {
        std::cerr << "[visual-localization] primary and shadow keyframe "
                     "index paths must differ" << std::endl;
        return false;
    }
    if (options.keyframe_index && !strictKeyframeIndexPath.empty() &&
        (strictKeyframeIndexPath == primaryKeyframeIndexPath ||
         strictKeyframeIndexPath == shadowKeyframeIndexPath)) {
        std::cerr << "[visual-localization] strict keyframe index path must "
                     "differ from the primary and shadow paths" << std::endl;
        return false;
    }
    if (!CheckCommonInputs(inputPath, options, &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }

    FrameInput inputInfo(inputPath, 0.0, cv::IMREAD_COLOR);
    if (!inputInfo.Open()) return false;
    RuntimeSettings runtime;
    if (!LoadRuntimeSettings(settingsPath, inputInfo.ImageSize(), &runtime,
                             &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }
    if (groundTruthMapBuild && !runtime.pinhole_camera) {
        std::cerr << "[visual-localization] build-gt requires a PinHole "
                     "camera model"
                  << std::endl;
        return false;
    }

    // The settings file is the authoritative rate for image directories;
    // directory readers otherwise fall back to 30 Hz before calibration is
    // available, which breaks synchronization with an IMU stream.
    inputInfo.SetImageSequenceFpsHint(runtime.fps);
    FrameInput depthInfo(options.depth, inputInfo.Fps(), cv::IMREAD_UNCHANGED);
    depthInfo.SetImageSequenceFpsHint(runtime.fps);
    if (!options.depth.empty()) {
        if (!depthInfo.Open()) return false;
        if (!FrameInput::ValidatePair(inputInfo, depthInfo, &error)) {
            std::cerr << "[visual-localization] RGB-D input mismatch: "
                      << error << std::endl;
            return false;
        }
    }
    std::vector<double> timestamps;
    if (!PrepareInputTimestamps(options.timestamps, inputInfo, &timestamps,
                                &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }

    std::vector<GroundTruthPose> groundTruthMapPoses;
    bool groundTruthMapIndexBased = false;
    if (groundTruthMapBuild) {
        if (!LoadGroundTruthPoses(options.gt_poses, options.gt_key_type,
                                  &groundTruthMapPoses,
                                  &groundTruthMapIndexBased, &error)) {
            std::cerr << "[visual-localization] ground-truth pose load failed: "
                      << error << std::endl;
            return false;
        }
        if (groundTruthMapIndexBased && timestamps.empty()) {
            std::cerr << "[visual-localization] frame-index ground truth "
                         "requires --timestamps for build-gt"
                      << std::endl;
            return false;
        }
    }

    const ORB_SLAM3::System::eSensor sensor = SensorFor(options);
    std::cout << "[visual-localization] "
              << (groundTruthMapBuild ? "build GT reference" :
                                        "build reference")
              << ": sensor="
              << (options.imu.empty()
                      ? (options.depth.empty() ? "monocular" : "RGB-D")
                      : (options.depth.empty() ? "monocular-inertial"
                                               : "RGB-D-inertial"))
              << " frames=" << inputInfo.FrameCount()
              << " effective_size=" << runtime.camera.width << "x"
              << runtime.camera.height << std::endl;

    ORB_SLAM3::System slam(vocabularyPath, settingsPath, sensor, false);
    ORB_SLAM3::VideoProcessor processor(
        &slam, inputPath, options.depth, runtime.fps, timestamps, options.imu);
    processor.ProcessVideo();
    // Freeze LocalMapping and LoopClosing before comparing Atlas maps. Their
    // keyframe and MapPoint counts can still change after the last input frame.
    slam.Shutdown();
    if (!WriteFinalizedSlamTrajectory(
            options.slam_trajectory_output, slam, &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }
    if (!groundTruthMapBuild && !options.atlas_output.empty()) {
        const std::string atlasPath = AtlasArtifactPath(options.atlas_output);
        fs::path atlasOutput(atlasPath);
        if (!atlasOutput.parent_path().empty()) {
            fs::create_directories(atlasOutput.parent_path());
        }
        if (!slam.SaveAtlasToFile(atlasPath)) {
            std::cerr << "[visual-localization] failed to save ORB-SLAM "
                         "Atlas: " << atlasPath << std::endl;
            return false;
        }
        std::cout << "[visual-localization] raw ORB-SLAM Atlas written: "
                  << atlasPath << std::endl;
    }

    if (groundTruthMapBuild) {
        std::vector<ORB_SLAM3::Map*> maps = slam.GetAllMaps();
        maps.erase(std::remove_if(
                       maps.begin(), maps.end(),
                       [](ORB_SLAM3::Map* candidate) {
                           return !candidate || candidate->IsBad() ||
                                  candidate->KeyFramesInMap() == 0 ||
                                  candidate->MapPointsInMap() == 0;
                       }),
                   maps.end());
        std::sort(maps.begin(), maps.end(),
                  [](ORB_SLAM3::Map* left, ORB_SLAM3::Map* right) {
                      return left->GetId() < right->GetId();
                  });
        if (maps.empty()) {
            std::cerr << "[visual-localization] reference SLAM produced no "
                         "usable Atlas map"
                      << std::endl;
            return false;
        }
        std::size_t totalMapPoints = 0;
        std::size_t totalKeyframes = 0;
        for (ORB_SLAM3::Map* candidate : maps) {
            totalMapPoints += candidate->GetAllMapPoints().size();
            totalKeyframes += candidate->GetAllKeyFrames().size();
        }
        std::cout << "[visual-localization] GT Atlas export: maps="
                  << maps.size() << " map_points=" << totalMapPoints
                  << " keyframes=" << totalKeyframes << std::endl;
        if (!ExportGroundTruthFeatureMap(
                maps, groundTruthMapPoses, groundTruthMapIndexBased,
                timestamps, featureMapPath, primaryKeyframeIndexPath,
                runtime, options, &error)) {
            std::cerr << "[visual-localization] GT feature-map export failed: "
                      << error << std::endl;
            return false;
        }
        if (!options.atlas_output.empty()) {
            const std::string atlasPath =
                AtlasArtifactPath(options.atlas_output);
            fs::path atlasOutput(atlasPath);
            if (!atlasOutput.parent_path().empty()) {
                fs::create_directories(atlasOutput.parent_path());
            }
            if (!slam.SaveAtlasToFile(atlasPath)) {
                std::cerr << "[visual-localization] failed to save GT "
                             "corrected ORB-SLAM Atlas: " << atlasPath
                          << std::endl;
                return false;
            }
            std::cout << "[visual-localization] GT-corrected ORB-SLAM "
                         "Atlas written: " << atlasPath << std::endl;
        }
        std::cout << "[visual-localization] GT reference build finished: "
                  << "atlas_maps=" << maps.size()
                  << " map_points=" << totalMapPoints
                  << " keyframes=" << totalKeyframes << std::endl;
        return true;
    }

    ORB_SLAM3::Map* map = processor.SelectBestMap();
    if (!map) {
        std::cerr << "[visual-localization] reference SLAM produced no map"
                  << std::endl;
        return false;
    }
    if (!map || map->GetAllMapPoints().empty()) {
        std::cerr << "[visual-localization] reference map has no MapPoints"
                  << std::endl;
        return false;
    }

    SimilarityCalibration similarity;
    if (options.gt_poses_provided) {
        std::vector<GroundTruthPose> groundTruthPoses;
        bool indexBased = false;
        if (!LoadGroundTruthPoses(options.gt_poses, options.gt_key_type,
                                  &groundTruthPoses,
                                  &indexBased, &error) ||
            !CalibrateMapToGroundTruth(
                map, groundTruthPoses, indexBased, timestamps, runtime.fps,
                &similarity, &error)) {
            std::cerr << "[visual-localization] Sim(3) calibration failed: "
                      << error << std::endl;
            return false;
        }
        std::cout << "[visual-localization] Sim(3) calibration: matched_kfs="
                  << similarity.matched_keyframes << "/"
                  << similarity.total_keyframes << " scale="
                  << similarity.scale << " center_rmse_m="
                  << similarity.center_rmse_m << " center_p95_m="
                  << similarity.center_p95_m << " inliers="
                  << similarity.inlier_keyframes << " inlier_rmse_m="
                  << similarity.inlier_rmse_m << std::endl;
    }

    const ORB_SLAM3::VisualLandmarkGeometryConfig primaryGeometryConfig =
        MakeLandmarkGeometryConfig(options);
    ORB_SLAM3::VisualFeatureMap featureMap;
    ORB_SLAM3::VisualLandmarkGeometryReport landmarkGeometryReport;
    if (!ExportReferenceFeatureMap(
            map, featureMapPath, primaryKeyframeIndexPath, "primary",
            runtime, options, similarity, primaryGeometryConfig, &featureMap,
            &landmarkGeometryReport, &error)) {
        std::cerr << "[visual-localization] primary feature-map export failed: "
                  << error << std::endl;
        return false;
    }
    if (!options.landmark_geometry_diagnostics.empty()) {
        if (!WriteLandmarkGeometryDiagnostics(
                options.landmark_geometry_diagnostics, map,
                primaryGeometryConfig, featureMap, similarity, &error)) {
            std::cerr << "[visual-localization] landmark diagnostics failed: "
                      << error << std::endl;
            return false;
        }
        std::cout << "[visual-localization] landmark diagnostics written: "
                  << options.landmark_geometry_diagnostics << std::endl;
    }

    if (!options.landmark_geometry_strict_output.empty()) {
        const ORB_SLAM3::VisualLandmarkGeometryConfig strictGeometryConfig =
            MakeStrictLandmarkGeometryConfig(options);
        ORB_SLAM3::VisualFeatureMap strictFeatureMap;
        ORB_SLAM3::VisualLandmarkGeometryReport strictGeometryReport;
        if (!ExportReferenceFeatureMap(
                map, options.landmark_geometry_strict_output,
                strictKeyframeIndexPath, "strict", runtime, options,
                similarity, strictGeometryConfig, &strictFeatureMap,
                &strictGeometryReport, &error)) {
            std::cerr << "[visual-localization] strict feature-map export "
                         "failed: " << error << std::endl;
            return false;
        }
        if (!options.landmark_geometry_strict_diagnostics.empty()) {
            if (!WriteLandmarkGeometryDiagnostics(
                    options.landmark_geometry_strict_diagnostics, map,
                    strictGeometryConfig, strictFeatureMap, similarity,
                    &error)) {
                std::cerr << "[visual-localization] strict landmark "
                             "diagnostics failed: " << error << std::endl;
                return false;
            }
            std::cout << "[visual-localization] strict landmark diagnostics "
                         "written: "
                      << options.landmark_geometry_strict_diagnostics
                      << std::endl;
        }
        std::cout << "[visual-localization] same-map strict candidate: "
                  << "features=" << strictFeatureMap.Size()
                  << " distance_mad_multiplier="
                  << strictGeometryConfig.distance_log_mad_multiplier
                  << " minimum_distance_ratio="
                  << strictGeometryConfig.minimum_distance_outlier_ratio
                  << std::endl;
    }

    if (!options.landmark_geometry_ab_output.empty()) {
        ORB_SLAM3::VisualLandmarkGeometryConfig shadowGeometryConfig =
            primaryGeometryConfig;
        shadowGeometryConfig.enabled = !primaryGeometryConfig.enabled;
        ORB_SLAM3::VisualFeatureMap shadowFeatureMap;
        ORB_SLAM3::VisualLandmarkGeometryReport shadowGeometryReport;
        if (!ExportReferenceFeatureMap(
                map, options.landmark_geometry_ab_output,
                shadowKeyframeIndexPath, "shadow", runtime, options,
                similarity, shadowGeometryConfig, &shadowFeatureMap,
                &shadowGeometryReport, &error)) {
            std::cerr << "[visual-localization] shadow feature-map export "
                         "failed: " << error << std::endl;
            return false;
        }
        std::cout << "[visual-localization] same-map landmark geometry A/B: "
                  << "primary_gate="
                  << (primaryGeometryConfig.enabled ? 1 : 0)
                  << " primary_features=" << featureMap.Size()
                  << " shadow_gate="
                  << (shadowGeometryConfig.enabled ? 1 : 0)
                  << " shadow_features=" << shadowFeatureMap.Size()
                  << std::endl;
    }
    if (similarity.valid) {
        const std::string reportPath = options.gt_report.empty()
            ? featureMapPath + ".sim3.txt" : options.gt_report;
        fs::path reportOutput(reportPath);
        if (!reportOutput.parent_path().empty()) {
            fs::create_directories(reportOutput.parent_path());
        }
        if (!WriteSimilarityReport(reportPath, similarity, &error)) {
            std::cerr << "[visual-localization] Sim(3) report failed: "
                      << error << std::endl;
            return false;
        }
        std::cout << "[visual-localization] Sim(3) report written: "
                  << reportPath << std::endl;
    }
    std::cout << "[visual-localization] reference build finished: map_points="
              << map->GetAllMapPoints().size()
              << " keyframes=" << map->KeyFramesInMap() << std::endl;
    return true;
}

bool RunQuery(const std::string& vocabularyPath,
              const std::string& settingsPath,
              const std::string& featureMapPath,
              const std::string& inputPath,
              const std::string& reportPath,
    const CommandOptions& options) {
    const auto queryStartTime = std::chrono::steady_clock::now();
    std::string error;
    const bool independentCoordinateMode = !options.imu.empty();
    const bool relaxedUpdateProfile = options.relaxed_update_profile || [] {
        const char* value = std::getenv("ROOM_MAPPING_RELAXED_UPDATE_PROFILE");
        if (!value) return false;
        return std::string(value) == "1" || std::string(value) == "true" ||
               std::string(value) == "TRUE";
    }();
    if (relaxedUpdateProfile) {
        std::cout << "[visual-localization] experimental relaxed update profile enabled"
                  << std::endl;
    }
    const bool postScanOnlyMapUpdateMode =
        independentCoordinateMode && !options.disable_map_update;
    const bool simpleWholeScanUpdate = postScanOnlyMapUpdateMode &&
        options.depth.empty();
    const bool finalizedBridgeReplayEnabled =
        options.finalized_update_replay && !independentCoordinateMode;
    const bool queryUpdateEnabled = !options.disable_map_update;
    const fs::path reportFile(reportPath);
    const std::string automaticUpdateOutput =
        (reportFile.parent_path() /
         fs::path(reportFile.stem().string() + "_updated.vmap")).string();
    const std::string declaredUpdateOutput = !queryUpdateEnabled
        ? std::string()
        : (!options.reference_first_update_output.empty()
               ? options.reference_first_update_output
               : (!options.update_output.empty()
                      ? options.update_output : automaticUpdateOutput));
    if (independentCoordinateMode && !options.atlas_load.empty()) {
        std::cerr << "[visual-localization] --atlas-load is not supported with "
                     "independent IMU coordinates because Atlas map merging "
                     "can change the SLAM odometry frame; load the persistent "
                     "feature map with --map instead"
                  << std::endl;
        return false;
    }
    // Map-VIO remains available only as an explicitly requested diagnostic.
    // The live output and map constraints belong to Tracker itself.
    const bool mapVioHistoryRequested = !options.imu.empty() &&
        !options.map_vio_history_output.empty();
    // Normal monocular+IMU updates consume final MapPoints and KeyFrames
    // directly. The historical reconstruction archive belongs only to the
    // other update/diagnostic paths.
    const bool finalizedObservationCapture =
        !simpleWholeScanUpdate && (!options.exploration_submap_output.empty() ||
        !options.finalized_observations_output.empty() ||
        options.finalized_observation_update ||
        finalizedBridgeReplayEnabled ||
        (independentCoordinateMode && queryUpdateEnabled) ||
        !options.update_output.empty() ||
        !options.reference_first_update_output.empty());
    const std::string postScanAlignmentPath =
        reportPath + ".post_scan_alignment.csv";
    const std::string mapVioHistoryPath =
        options.map_vio_history_output.empty()
            ? reportPath + ".map_vio_history.csv"
            : options.map_vio_history_output;
    const std::string pnpPoseReportPath = options.pnp_match_report.empty()
        ? std::string() : options.pnp_match_report + ".poses.csv";
    if (mapVioHistoryRequested || !options.pnp_match_report.empty() ||
        (postScanOnlyMapUpdateMode && options.lifecycle_updates)) {
        std::vector<std::pair<std::string, std::string>> distinctOutputs;
        if (mapVioHistoryRequested)
            distinctOutputs.emplace_back("Map-VIO history",mapVioHistoryPath);
        std::vector<std::pair<std::string, std::string>> otherOutputs{
            {"query report", reportPath},
            {"updated map", declaredUpdateOutput},
            {"SLAM trajectory", options.slam_trajectory_output},
            {"closed-gap trajectory", options.closed_gap_trajectory_output},
            {"exploration submap", options.exploration_submap_output},
            {"finalized observations", options.finalized_observations_output},
            {"localization A/B report", options.localization_ab_report},
            {"PnP match report", options.pnp_match_report},
            {"PnP pose covariance report", pnpPoseReportPath},
            {"post-scan alignment report", postScanAlignmentPath},
            {"post-scan appearance report", reportPath + ".post_scan_appearance_audit.csv"}};
        if (postScanOnlyMapUpdateMode && options.lifecycle_updates) {
            otherOutputs.emplace_back("post-scan reference frames",
                reportPath + ".post_scan_reference_frames.yaml");
            otherOutputs.emplace_back("post-scan reference change report",
                reportPath + ".post_scan_reference_change_audit.csv");
        }
        if (queryUpdateEnabled) {
            otherOutputs.emplace_back("updated index",DefaultKeyframeIndexPath(declaredUpdateOutput));
        }
        const auto addMapOutput = [&](const std::string& label,
                                      const std::string& path) {
            if (path.empty()) return;
            otherOutputs.emplace_back(label, path);
            if (options.keyframe_index) {
                otherOutputs.emplace_back(
                    label + " keyframe index",
                    DefaultKeyframeIndexPath(path));
            }
        };
        addMapOutput("lifecycle viewpoint map",
                     options.lifecycle_viewpoint_ab_output);
        addMapOutput("session local-anchor map",
                     options.session_local_anchor_ab_output);
        addMapOutput("sparse-voxel segment map",
                     options.sparse_voxel_segment_ab_output);
        addMapOutput("finalized-similarity map",
                     options.finalized_similarity_ab_output);
        if (!options.session_track_diagnostics_prefix.empty()) {
            const std::string& prefix = options.session_track_diagnostics_prefix;
            const auto addDiagnostic = [&](const std::string& name) {
                otherOutputs.emplace_back("track diagnostic", prefix + name);
            };
            addDiagnostic("_primary_tracks.csv");
            addDiagnostic("_primary_audited_tracks.csv");
            const auto addFeatureDiagnostics = [&](const std::string& label) {
                addDiagnostic("_" + label + "_feature_observations.csv");
                addDiagnostic("_" + label + "_feature_provenance.csv");
            };
            if (!options.update_output.empty() ||
                !options.reference_first_update_output.empty())
                addFeatureDiagnostics("primary");
            if (options.session_local_anchor_ab) {
                addDiagnostic("_shadow_tracks.csv");
                addDiagnostic("_shadow_audited_tracks.csv");
            }
            if (!options.session_local_anchor_ab_output.empty()) {
                addFeatureDiagnostics("shadow");
            }
            if (!options.lifecycle_viewpoint_ab_output.empty())
                addFeatureDiagnostics("viewpoint_lifecycle");
            if (!options.sparse_voxel_segment_ab_output.empty())
                addFeatureDiagnostics("joint_gate_shadow");
            if (!options.finalized_similarity_ab_output.empty()) {
                addDiagnostic("_similarity_tracks.csv");
                addDiagnostic("_similarity_audited_tracks.csv");
                addFeatureDiagnostics("similarity");
            }
        }
        for (const auto& output : otherOutputs)
            if (!output.second.empty()) distinctOutputs.push_back(output);
        std::vector<std::pair<std::string, std::string>> generatedOutputs =
            distinctOutputs;
        const std::size_t declaredOutputCount = generatedOutputs.size();
        std::vector<std::pair<std::string, std::string>> inputs{
            {"vocabulary", vocabularyPath}, {"settings", settingsPath},
            {"feature map", featureMapPath},
            {"feature-map keyframe index",
             DefaultKeyframeIndexPath(featureMapPath)},
            {"feature-map belief repository",
             ORB_SLAM3::FeatureMapBeliefAdapter::RepositoryPath(featureMapPath)},
            {"RGB", inputPath}, {"depth", options.depth}, {"timestamps", options.timestamps},
            {"IMU", options.imu}, {"Atlas load", options.atlas_load.empty()
                ? std::string() : AtlasArtifactPath(options.atlas_load)}};
        if (options.reference_first_localization) {
            inputs.emplace_back("fallback feature map",
                options.localization_fallback_map.feature_map_path);
            inputs.emplace_back("fallback keyframe index",
                DefaultKeyframeIndexPath(
                    options.localization_fallback_map.feature_map_path));
            inputs.emplace_back("fallback belief repository",
                ORB_SLAM3::FeatureMapBeliefAdapter::RepositoryPath(
                    options.localization_fallback_map.feature_map_path));
        }
        for (const LocalizationAbMapSpec& arm : options.localization_ab_maps) {
            inputs.emplace_back("localization A/B feature map",
                                 arm.feature_map_path);
            inputs.emplace_back("localization A/B keyframe index",
                                 DefaultKeyframeIndexPath(arm.feature_map_path));
            inputs.emplace_back("localization A/B belief repository",
                ORB_SLAM3::FeatureMapBeliefAdapter::RepositoryPath(arm.feature_map_path));
        }
        if (finalizedObservationCapture && !independentCoordinateMode) {
            const fs::path reportFile(reportPath);
            const std::string retroactivePath =
                options.exploration_submap_output.empty()
                    ? (reportFile.parent_path() /
                       fs::path(reportFile.stem().string() +
                                "_retroactive.csv")).string()
                    : options.exploration_submap_output + ".retroactive.csv";
            const std::string globalTrajectoryPath =
                options.exploration_submap_output.empty()
                    ? (reportFile.parent_path() /
                       fs::path(reportFile.stem().string() +
                                "_global_optimized.csv")).string()
                    : options.exploration_submap_output +
                          ".global_optimized.csv";
            generatedOutputs.emplace_back(
                "retroactive registration", retroactivePath);
            generatedOutputs.emplace_back(
                "retroactive global trajectory", globalTrajectoryPath);
        }
        if (finalizedBridgeReplayEnabled) {
            const fs::path reportFile(reportPath);
            generatedOutputs.emplace_back(
                "finalized bridge trace",
                (reportFile.parent_path() /
                 fs::path(reportFile.stem().string() +
                          "_finalized_bridge.csv")).string());
            if (!options.finalized_similarity_ab_output.empty()) {
                generatedOutputs.emplace_back(
                    "finalized similarity bridge trace",
                    (reportFile.parent_path() /
                     fs::path(reportFile.stem().string() +
                              "_finalized_similarity_bridge.csv")).string());
            }
        }
        for (std::size_t index = declaredOutputCount;
             index < generatedOutputs.size(); ++index)
            distinctOutputs.push_back(generatedOutputs[index]);
        if (!CheckOutputTargetsAreNotDirectories(generatedOutputs, &error) ||
            !CheckDistinctOutputPaths(distinctOutputs, &error) ||
            !CheckOutputInputPathCollisions(generatedOutputs, inputs, &error) ||
            !CheckOutputsOutsideInputDirectories(generatedOutputs, inputs, &error)) {
            if (!error.empty())
                std::cerr << "[visual-localization] query output paths: "
                          << error << std::endl;
            return false;
        }
    }
    if (!options.atlas_output.empty()) {
        std::cerr << "[visual-localization] --atlas-output is only valid "
                     "for build/build-gt" << std::endl;
        return false;
    }
    if (!options.atlas_load.empty() &&
        !FileExists(AtlasArtifactPath(options.atlas_load))) {
        std::cerr << "[visual-localization] Atlas file not found: "
                  << AtlasArtifactPath(options.atlas_load) << std::endl;
        return false;
    }
    if (options.gt_poses_provided) {
        std::cerr << "[visual-localization] query does not accept --gt-poses; "
                     "use ground truth only in offline evaluation"
                  << std::endl;
        return false;
    }
    if (!options.localization_ab_maps.empty() &&
        options.localization_ab_report.empty()) {
        std::cerr << "[visual-localization] --localization-ab-map requires "
                     "--localization-ab-report"
                  << std::endl;
        return false;
    }
    if (!options.localization_ab_report.empty() &&
        NormalizedAbsolutePath(options.localization_ab_report) ==
            NormalizedAbsolutePath(reportPath)) {
        std::cerr << "[visual-localization] localization A/B report must "
                     "differ from the primary query report"
                  << std::endl;
        return false;
    }
    if (!options.closed_gap_trajectory_output.empty()) {
        const std::string trajectoryPath =
            NormalizedAbsolutePath(options.closed_gap_trajectory_output);
        const std::vector<std::string> conflictingPaths{
            featureMapPath, reportPath, inputPath, options.timestamps,
            options.imu, options.update_output, options.slam_trajectory_output,
            options.localization_ab_report, options.pnp_match_report,
            options.atlas_load};
        for (const std::string& path : conflictingPaths) {
            if (!path.empty() &&
                trajectoryPath == NormalizedAbsolutePath(path)) {
                std::cerr << "[visual-localization] closed-gap trajectory "
                             "output conflicts with another input or output: "
                          << path << std::endl;
                return false;
            }
        }
    }
    if (!options.exploration_submap_output.empty()) {
        const std::string explorationPath =
            NormalizedAbsolutePath(options.exploration_submap_output);
        const std::vector<std::string> conflictingPaths{
            featureMapPath, reportPath, inputPath, options.timestamps,
            options.imu, options.update_output, options.slam_trajectory_output,
            options.closed_gap_trajectory_output,
            options.localization_ab_report, options.pnp_match_report,
            options.atlas_load};
        for (const std::string& path : conflictingPaths) {
            if (!path.empty() &&
                explorationPath == NormalizedAbsolutePath(path)) {
                std::cerr << "[visual-localization] exploration submap output "
                             "conflicts with another input or output: "
                          << path << std::endl;
                return false;
            }
        }
    }
    if (!options.finalized_observations_output.empty()) {
        const std::string finalizedObservationPath =
            NormalizedAbsolutePath(options.finalized_observations_output);
        const std::vector<std::string> conflictingPaths{
            featureMapPath, reportPath, inputPath, options.timestamps,
            options.imu, options.update_output, options.slam_trajectory_output,
            options.closed_gap_trajectory_output,
            options.exploration_submap_output, options.localization_ab_report,
            options.pnp_match_report, options.atlas_load};
        for (const std::string& path : conflictingPaths) {
            if (!path.empty() &&
                finalizedObservationPath == NormalizedAbsolutePath(path)) {
                std::cerr << "[visual-localization] finalized observation "
                             "output conflicts with another input or output: "
                          << path << std::endl;
                return false;
            }
        }
    }
    if (options.finalized_observation_update &&
        declaredUpdateOutput.empty()) {
        std::cerr << "[visual-localization] --finalized-observation-update "
                     "requires an enabled map-update output" << std::endl;
        return false;
    }
    if (options.finalized_observation_update &&
        options.reference_first_localization) {
        std::cerr << "[visual-localization] --finalized-observation-update "
                     "cannot be combined with reference-first localization" 
                  << std::endl;
        return false;
    }
    const bool fallbackMapProvided =
        !options.localization_fallback_map.feature_map_path.empty();
    if (options.reference_first_localization != fallbackMapProvided) {
        std::cerr << "[visual-localization] --reference-first-localization and "
                     "--localization-fallback-map must be used together"
                  << std::endl;
        return false;
    }
    if (options.reference_first_localization &&
        !options.update_output.empty()) {
        std::cerr << "[visual-localization] reference-first localization "
                     "cannot write the reference map; use "
                     "--reference-first-update-output for the fallback "
                     "descendant"
                  << std::endl;
        return false;
    }
    if (options.reference_first_localization &&
        options.lifecycle_updates &&
        options.reference_first_update_output.empty()) {
        std::cerr << "[visual-localization] reference-first localization "
                     "requires an explicit fallback update target when "
                     "lifecycle updates are enabled; pass "
                     "--reference-first-update-output or "
                     "--no-lifecycle-updates"
                  << std::endl;
        return false;
    }
    if (!options.reference_first_localization &&
        !options.reference_first_update_output.empty()) {
        std::cerr << "[visual-localization] --reference-first-update-output "
                     "requires --reference-first-localization"
                  << std::endl;
        return false;
    }
    if (options.reference_first_localization &&
        NormalizedAbsolutePath(
            options.localization_fallback_map.feature_map_path) ==
            NormalizedAbsolutePath(featureMapPath)) {
        std::cerr << "[visual-localization] localization fallback map must "
                     "differ from the reference map" << std::endl;
        return false;
    }
    if (options.reference_first_localization &&
        !options.reference_first_update_output.empty()) {
        const std::string updatePath = NormalizedAbsolutePath(
            options.reference_first_update_output);
        if (updatePath == NormalizedAbsolutePath(featureMapPath) ||
            updatePath == NormalizedAbsolutePath(
                options.localization_fallback_map.feature_map_path)) {
            std::cerr << "[visual-localization] reference-first update output "
                         "must differ from both input maps"
                      << std::endl;
            return false;
        }
    }
    if (ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
            options.reference_first_localization,
            !options.reference_first_update_output.empty(),
            !options.lifecycle_viewpoint_ab_output.empty(),
            !options.session_local_anchor_ab_output.empty(),
            !options.sparse_voxel_segment_ab_output.empty(),
            !options.finalized_similarity_ab_output.empty())) {
        std::cerr << "[visual-localization] "
                     "--reference-first-update-output cannot be combined "
                     "with --lifecycle-viewpoint-ab-output, "
                     "--session-local-anchor-ab-output, "
                     "--sparse-voxel-segment-ab-output, or "
                     "--finalized-similarity-ab-output: those shadow arms "
                     "clone the reference map and cannot accept fallback-map "
                     "feature indices; run the shadow experiment separately"
                  << std::endl;
        return false;
    }
    if (!options.pnp_match_report.empty()) {
        const std::string pnpPath =
            NormalizedAbsolutePath(options.pnp_match_report);
        if (pnpPath == NormalizedAbsolutePath(reportPath) ||
            (!options.localization_ab_report.empty() &&
             pnpPath == NormalizedAbsolutePath(
                            options.localization_ab_report))) {
            std::cerr << "[visual-localization] PnP match report must differ "
                         "from other query reports" << std::endl;
            return false;
        }
    }
    std::unordered_set<std::string> localizationAbLabels;
    std::unordered_set<std::string> localizationAbPaths;
    if (options.reference_first_localization) {
        localizationAbLabels.insert(options.localization_fallback_map.label);
        localizationAbPaths.insert(NormalizedAbsolutePath(
            options.localization_fallback_map.feature_map_path));
    }
    for (const LocalizationAbMapSpec& spec :
         options.localization_ab_maps) {
        if (!localizationAbLabels.insert(spec.label).second) {
            std::cerr << "[visual-localization] duplicate localization A/B "
                         "label: " << spec.label << std::endl;
            return false;
        }
        const std::string normalizedArmPath =
            NormalizedAbsolutePath(spec.feature_map_path);
        if (normalizedArmPath == NormalizedAbsolutePath(featureMapPath) ||
            !localizationAbPaths.insert(normalizedArmPath).second) {
            std::cerr << "[visual-localization] localization A/B maps must be "
                         "unique and differ from the control: "
                      << spec.feature_map_path << std::endl;
            return false;
        }
    }
    if (!options.session_local_anchor_ab_output.empty() &&
        (!options.session_local_anchor_ab || options.update_output.empty())) {
        std::cerr << "[visual-localization] --session-local-anchor-ab-output "
                     "requires --session-local-anchor-ab and --update-output"
                  << std::endl;
        return false;
    }
    if (!options.session_local_anchor_ab_output.empty() &&
        options.session_local_anchor_ab_output == options.update_output) {
        std::cerr << "[visual-localization] primary and shadow update outputs "
                     "must be different"
                  << std::endl;
        return false;
    }
    if (!options.lifecycle_viewpoint_ab_output.empty() &&
        (options.update_output.empty() || !options.lifecycle_updates)) {
        std::cerr << "[visual-localization] "
                     "--lifecycle-viewpoint-ab-output requires "
                     "--update-output and lifecycle updates" << std::endl;
        return false;
    }
    if (!options.lifecycle_viewpoint_ab_output.empty() &&
        (options.lifecycle_viewpoint_ab_output == options.update_output ||
         options.lifecycle_viewpoint_ab_output ==
             options.session_local_anchor_ab_output ||
         options.lifecycle_viewpoint_ab_output ==
             options.sparse_voxel_segment_ab_output)) {
        std::cerr << "[visual-localization] lifecycle viewpoint shadow output "
                     "must differ from every other update output" << std::endl;
        return false;
    }
    if (!options.sparse_voxel_segment_ab_output.empty() &&
        options.update_output.empty()) {
        std::cerr << "[visual-localization] "
                     "--sparse-voxel-segment-ab-output requires "
                     "--update-output" << std::endl;
        return false;
    }
    if (!options.sparse_voxel_segment_ab_output.empty() &&
        options.sparse_voxel_segment_ab_output == options.update_output) {
        std::cerr << "[visual-localization] primary and joint-gate shadow "
                     "update outputs must be different" << std::endl;
        return false;
    }
    if (!options.sparse_voxel_segment_ab_output.empty() &&
        options.session_local_anchor_ab) {
        std::cerr << "[visual-localization] sparse voxel segment A/B and "
                     "session local-anchor A/B cannot run together"
                  << std::endl;
        return false;
    }
    if (!options.sparse_voxel_segment_ab_output.empty() &&
        (!options.sparse_voxel_audit || !options.depth.empty())) {
        std::cerr << "[visual-localization] sparse voxel segment A/B requires "
                     "the RGB-only sparse voxel audit" << std::endl;
        return false;
    }
    if (!options.finalized_similarity_ab_output.empty()) {
        if (!finalizedBridgeReplayEnabled || options.update_output.empty()) {
            std::cerr << "[visual-localization] finalized similarity A/B "
                         "requires finalized update replay and --update-output"
                      << std::endl;
            return false;
        }
        if (options.finalized_similarity_bridge) {
            std::cerr << "[visual-localization] finalized similarity A/B "
                         "cannot be combined with --finalized-similarity-bridge"
                      << std::endl;
            return false;
        }
        if (options.finalized_similarity_ab_output == options.update_output ||
            options.finalized_similarity_ab_output ==
                options.session_local_anchor_ab_output ||
            options.finalized_similarity_ab_output ==
                options.lifecycle_viewpoint_ab_output ||
            options.finalized_similarity_ab_output ==
                options.sparse_voxel_segment_ab_output) {
            std::cerr << "[visual-localization] finalized similarity A/B "
                         "output must differ from every other update output"
                      << std::endl;
            return false;
        }
        if (options.session_local_anchor_ab ||
            !options.lifecycle_viewpoint_ab_output.empty() ||
            !options.sparse_voxel_segment_ab_output.empty()) {
            std::cerr << "[visual-localization] finalized similarity A/B "
                         "cannot be combined with another update A/B arm"
                      << std::endl;
            return false;
        }
        if (!options.sparse_voxel_audit || !options.depth.empty()) {
            std::cerr << "[visual-localization] finalized similarity A/B "
                         "requires the RGB-only sparse voxel audit"
                      << std::endl;
            return false;
        }
        const std::string inputIndexPath =
            options.keyframe_index_path.empty()
                ? DefaultKeyframeIndexPath(featureMapPath)
                : options.keyframe_index_path;
        std::unordered_set<std::string> inputArtifacts{
            NormalizedAbsolutePath(featureMapPath),
            NormalizedAbsolutePath(inputIndexPath)};
        std::unordered_set<std::string> outputArtifacts;
        const std::vector<std::string> abOutputs{
            options.update_output,
            options.finalized_similarity_ab_output};
        for (const std::string& output : abOutputs) {
            const std::vector<std::string> artifacts{
                NormalizedAbsolutePath(output),
                NormalizedAbsolutePath(DefaultKeyframeIndexPath(output))};
            for (const std::string& artifact : artifacts) {
                if (inputArtifacts.count(artifact) != 0) {
                    std::cerr << "[visual-localization] finalized similarity "
                                 "A/B output would overwrite an input map or "
                                 "keyframe index: " << artifact << std::endl;
                    return false;
                }
                if (!outputArtifacts.insert(artifact).second) {
                    std::cerr << "[visual-localization] finalized similarity "
                                 "A/B map and keyframe-index outputs overlap: "
                              << artifact << std::endl;
                    return false;
                }
            }
        }
    }
    if (!CheckCommonInputs(inputPath, options, &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }

    ORB_SLAM3::VisualFeatureMap featureMap;
    ORB_SLAM3::VisualCameraModel mapCamera;
    if (!ORB_SLAM3::VisualFeatureMap::Load(
            featureMapPath, &featureMap, &mapCamera, &error)) {
        std::cerr << "[visual-localization] feature-map load failed: "
                  << error << std::endl;
        return false;
    }

    FrameInput inputInfo(inputPath, 0.0, cv::IMREAD_COLOR);
    if (!inputInfo.Open()) return false;
    RuntimeSettings runtime;
    if (!LoadRuntimeSettings(settingsPath, inputInfo.ImageSize(), &runtime,
                             &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }
    if (CameraDifference(mapCamera, runtime.camera)) {
        std::cerr << "[visual-localization] warning: query calibration differs "
                     "from the calibration stored with the feature map"
                  << std::endl;
    }

    ORB_SLAM3::VisualKeyframeIndex keyframeIndex;
    bool keyframeIndexLoaded = false;
    const std::string keyframeIndexPath = options.keyframe_index_path.empty()
        ? DefaultKeyframeIndexPath(featureMapPath)
        : options.keyframe_index_path;
    if (options.keyframe_index && FileExists(keyframeIndexPath)) {
        std::string indexError;
        const bool loaded = ORB_SLAM3::VisualKeyframeIndex::Load(
            keyframeIndexPath, &keyframeIndex, &indexError);
        if (loaded && keyframeIndex.CompatibleWithFeatureMap(featureMap)) {
            keyframeIndexLoaded = true;
            std::cout << "[visual-localization] keyframe index loaded: "
                      << keyframeIndexPath << " records="
                      << keyframeIndex.Size()
                      << " descriptor_references="
                      << keyframeIndex.StoredDescriptorReferences()
                      << " unique_landmarks="
                      << keyframeIndex.UniqueDescriptorCount() << std::endl;
            std::cout << "[visual-localization] keyframe retrieval config: "
                      << "coarse_index="
                      << (options.keyframe_coarse_index ? 1 : 0)
                      << " coarse_neighbours="
                      << options.keyframe_coarse_search_neighbours
                      << " coarse_query_descriptors="
                      << options.keyframe_coarse_max_query_descriptors
                      << " coarse_max_candidates="
                      << options.keyframe_coarse_max_candidates << std::endl;
        } else {
            if (loaded && indexError.empty()) {
                indexError = "sidecar fingerprint/count does not match feature map";
            }
            std::cerr << "[visual-localization] warning: keyframe index "
                         "ignored: " << indexError << std::endl;
        }
    } else if (options.keyframe_index) {
        std::cout << "[visual-localization] keyframe index not found; "
                     "using landmark retrieval: " << keyframeIndexPath
                  << std::endl;
    }

    inputInfo.SetImageSequenceFpsHint(runtime.fps);
    FrameInput depthInfo(options.depth, inputInfo.Fps(), cv::IMREAD_UNCHANGED);
    depthInfo.SetImageSequenceFpsHint(runtime.fps);
    if (!options.depth.empty()) {
        if (!depthInfo.Open()) return false;
        if (!FrameInput::ValidatePair(inputInfo, depthInfo, &error)) {
            std::cerr << "[visual-localization] RGB-D input mismatch: "
                      << error << std::endl;
            return false;
        }
    }
    std::vector<double> timestamps;
    if (!PrepareInputTimestamps(options.timestamps, inputInfo, &timestamps,
                                &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }

    ImuInput imuInput;
    const bool useImu = independentCoordinateMode;
    const bool independentMapVioBackendEnabled =
        independentCoordinateMode && !options.map_vio_history_output.empty();
    const bool fixedScaleImuBootstrapRequested =
        EnvironmentInt("ROOM_MAPPING_FIXED_SCALE_IMU_BOOTSTRAP", 0) != 0;
    // The fixed-scale bootstrap installs an external world into Tracker and
    // therefore belongs to the retired global-coordinate path.  Independent
    // IMU runs deliberately keep Tracker/SLAM in their own local frame and
    // use the prior only for relative constraints.  Keep the legacy gate
    // explicit so setting the old environment variable cannot silently mix
    // the two coordinate models.
    const bool fixedScaleImuBootstrap =
        fixedScaleImuBootstrapRequested && useImu &&
        options.depth.empty() && !independentCoordinateMode;
    if (fixedScaleImuBootstrapRequested && independentCoordinateMode) {
        std::cerr << "[visual-localization] ignoring "
                     "ROOM_MAPPING_FIXED_SCALE_IMU_BOOTSTRAP in independent "
                     "IMU coordinate mode; scan-end registration will use "
                     "guarded Sim(3) unless a metric map revision is audited"
                  << std::endl;
    }
    if (useImu) {
        if (timestamps.empty()) {
            std::cerr << "[visual-localization] --imu requires --timestamps"
                      << std::endl;
            return false;
        }
        if (!imuInput.Load(options.imu, &error)) {
            std::cerr << "[visual-localization] " << error << std::endl;
            return false;
        }
    }

    int startFrame = std::max(0, EnvironmentInt("ROOM_MAPPING_START_FRAME", 0));
    int endFrame = EnvironmentInt("ROOM_MAPPING_END_FRAME", -1);
    if (inputInfo.FrameCount() > 0 &&
        (endFrame < 0 || endFrame > inputInfo.FrameCount())) {
        endFrame = inputInfo.FrameCount();
    }
    if (!timestamps.empty() &&
        (endFrame < 0 || endFrame > static_cast<int>(timestamps.size()))) {
        endFrame = static_cast<int>(timestamps.size());
    }
    if (endFrame >= 0 && endFrame <= startFrame) {
        std::cerr << "[visual-localization] invalid frame range ["
                  << startFrame << "," << endFrame << ")" << std::endl;
        return false;
    }
    if (useImu) {
        const int requestedStart = startFrame;
        const int requestedEnd = endFrame;
        while (startFrame < endFrame &&
               imuInput.FirstTimestamp() >
                   timestamps[static_cast<std::size_t>(startFrame)] + 0.01) {
            ++startFrame;
        }
        while (endFrame > startFrame &&
               imuInput.LastTimestamp() <
                   timestamps[static_cast<std::size_t>(endFrame - 1)] - 0.01) {
            --endFrame;
        }
        if (startFrame != requestedStart || endFrame != requestedEnd) {
            std::cout << "[visual-localization] IMU-covered range ["
                      << requestedStart << "," << requestedEnd << ") -> ["
                      << startFrame << "," << endFrame << ")" << std::endl;
        }
        if (endFrame <= startFrame ||
            !imuInput.Covers(
                timestamps[static_cast<std::size_t>(startFrame)],
                timestamps[static_cast<std::size_t>(endFrame - 1)], 0.01,
                &error)) {
            std::cerr << "[visual-localization] invalid IMU range: "
                      << error << std::endl;
            return false;
        }
        if (startFrame > 0) {
            imuInput.ConsumeThrough(
                timestamps[static_cast<std::size_t>(startFrame - 1)]);
        }
    }

    ORB_SLAM3::VisualLocalizationConfig localizerConfig =
        MakeLocalizerConfig(runtime, options);
    const bool temporalMapTracking = options.depth.empty() && keyframeIndexLoaded &&
        EnvironmentInt("ROOM_MAPPING_TEMPORAL_MAP_TRACKING", 1) != 0;
    if(temporalMapTracking) localizerConfig.record_pnp_match_diagnostics = true;
    ORB_SLAM3::VisualLocalizer localizer(
        featureMap, runtime.camera, localizerConfig,
        keyframeIndexLoaded ? &keyframeIndex : nullptr);
    ORB_SLAM3::VisualTemporalMapTracker temporalMapTracker;
    const bool temporalFirst = temporalMapTracking &&
        EnvironmentInt("ROOM_MAPPING_TEMPORAL_FIRST", 1) != 0;
    const int globalRetrievalInterval = std::max(1, std::min(10,
        EnvironmentInt("ROOM_MAPPING_GLOBAL_RETRIEVAL_INTERVAL", 5)));
    int lastGlobalRetrievalFrame = -1;
    int lastGlobalRetrievalTrackingState = -1;
    const bool legacyRecoveryRetrievalEveryFrame =
        EnvironmentInt("ROOM_MAPPING_RECOVERY_RETRIEVAL_EVERY_FRAME", 0) != 0;
    const bool boundedTemporalRefresh =
        EnvironmentInt("ROOM_MAPPING_BOUNDED_TEMPORAL_REFRESH", 1) != 0;
    uint64_t lastGlobalRetrievalKeyframe = std::numeric_limits<uint64_t>::max();
    ORB_SLAM3::VisualLocalizationResult temporalMetadata;
    if(keyframeIndexLoaded && keyframeIndex.CompatibleWithFeatureMap(featureMap) &&
       keyframeIndex.ReferenceFeatureCount() <= featureMap.Size()) {
        temporalMetadata.appended_landmark_boundary_known = true;
        temporalMetadata.indexed_feature_count = static_cast<int>(
            keyframeIndex.ReferenceFeatureCount());
    }
    ReferenceFirstFallbackArm localizationFallbackArm;
    if (options.reference_first_localization) {
        localizationFallbackArm.spec = options.localization_fallback_map;
        localizationFallbackArm.feature_map.reset(
            new ORB_SLAM3::VisualFeatureMap());
        if (!ORB_SLAM3::VisualFeatureMap::Load(
                localizationFallbackArm.spec.feature_map_path,
                localizationFallbackArm.feature_map.get(),
                &localizationFallbackArm.camera, &error)) {
            std::cerr << "[visual-localization] localization fallback map load "
                         "failed: " << error << std::endl;
            return false;
        }
        if (CameraDifference(mapCamera, localizationFallbackArm.camera)) {
            // The 3-D feature coordinates and descriptors are camera-
            // independent.  PnP itself uses runtime.camera, so a fallback
            // map built from the other calibrated eye is valid for
            // cross-camera localization; retain its own metadata on save.
            std::cerr << "[visual-localization] warning: localization "
                         "fallback map uses different camera metadata; "
                         "running cross-camera with the runtime model"
                      << std::endl;
        }
        if (localizationFallbackArm.feature_map->Size() <= featureMap.Size() ||
            localizationFallbackArm.feature_map->PrefixFingerprint(
                featureMap.Size()) !=
                featureMap.PrefixFingerprint(featureMap.Size())) {
            std::cerr << "[visual-localization] localization fallback map is "
                         "not an append-only descendant of the reference map"
                      << std::endl;
            return false;
        }
        const std::string fallbackIndexPath = DefaultKeyframeIndexPath(
            localizationFallbackArm.spec.feature_map_path);
        localizationFallbackArm.keyframe_index.reset(
            new ORB_SLAM3::VisualKeyframeIndex());
        std::string fallbackIndexError;
        if (!options.keyframe_index || !FileExists(fallbackIndexPath) ||
            !ORB_SLAM3::VisualKeyframeIndex::Load(
                fallbackIndexPath,
                localizationFallbackArm.keyframe_index.get(),
                &fallbackIndexError) ||
            !localizationFallbackArm.keyframe_index->CompatibleWithFeatureMap(
                *localizationFallbackArm.feature_map) ||
            localizationFallbackArm.keyframe_index->ReferenceFeatureCount() !=
                featureMap.Size()) {
            if (fallbackIndexError.empty()) {
                fallbackIndexError =
                    "missing/incompatible sidecar or wrong reference boundary";
            }
            std::cerr << "[visual-localization] localization fallback index "
                         "required and invalid: " << fallbackIndexError
                      << std::endl;
            return false;
        }
        // Older updated maps may carry the inherited reference-only sidecar.
        // Its records are still valid because the map is append-only, but the
        // sidecar boundary must be promoted before a new generation can be
        // extended. This adds no fabricated observations: appended landmarks
        // remain available through the index's direct suffix cache until real
        // query records are added below.
        if (!options.reference_first_update_output.empty() &&
            localizationFallbackArm.keyframe_index->IndexedFeatureCount() <
                localizationFallbackArm.feature_map->Size()) {
            const std::size_t fallbackFeatureCount =
                localizationFallbackArm.feature_map->Size();
            const std::size_t referenceFeatureCount =
                localizationFallbackArm.keyframe_index->ReferenceFeatureCount();
            ORB_SLAM3::VisualKeyframeRecordVector records =
                localizationFallbackArm.keyframe_index->Records();
            if (!localizationFallbackArm.keyframe_index->SetRecords(
                    std::move(records), fallbackFeatureCount, &fallbackIndexError,
                    localizationFallbackArm.feature_map->PrefixFingerprint(
                        fallbackFeatureCount),
                    referenceFeatureCount)) {
                std::cerr << "[visual-localization] cannot promote fallback "
                             "keyframe index coverage: " << fallbackIndexError
                          << std::endl;
                return false;
            }
            std::cout << "[visual-localization] promoted fallback keyframe "
                         "index coverage: indexed="
                      << fallbackFeatureCount << " records="
                      << localizationFallbackArm.keyframe_index->Size()
                      << " reference_boundary=" << referenceFeatureCount
                      << std::endl;
        }
        localizationFallbackArm.localizer.reset(
            new ORB_SLAM3::VisualLocalizer(
                *localizationFallbackArm.feature_map, runtime.camera,
                localizerConfig,
                localizationFallbackArm.keyframe_index.get()));
        std::cout << "[visual-localization] reference-first fallback loaded: "
                  << "label=" << localizationFallbackArm.spec.label
                  << " reference_features=" << featureMap.Size()
                  << " fallback_features="
                  << localizationFallbackArm.feature_map->Size()
                  << " reference_boundary="
                  << localizationFallbackArm.keyframe_index->
                         ReferenceFeatureCount()
                  << " path="
                  << localizationFallbackArm.spec.feature_map_path << std::endl;
    }

    // Select the map that receives confirmed observations.  In reference-first
    // mode the reference map remains read-only and updates are written to the
    // loaded fallback descendant instead.
    const bool referenceFirstUpdateEnabled =
        options.reference_first_localization && queryUpdateEnabled &&
        (!options.reference_first_update_output.empty() ||
         options.update_output.empty());
    ORB_SLAM3::VisualFeatureMap* primaryUpdateMap = &featureMap;
    const ORB_SLAM3::VisualKeyframeIndex* primaryUpdateIndex =
        keyframeIndexLoaded ? &keyframeIndex : nullptr;
    ORB_SLAM3::VisualCameraModel primaryUpdateCamera = mapCamera;
    std::string primaryUpdateOutput = queryUpdateEnabled
        ? (options.update_output.empty()
               ? automaticUpdateOutput : options.update_output)
        : std::string();
    if (referenceFirstUpdateEnabled) {
        primaryUpdateMap = localizationFallbackArm.feature_map.get();
        primaryUpdateIndex = localizationFallbackArm.keyframe_index.get();
        primaryUpdateCamera = localizationFallbackArm.camera;
        primaryUpdateOutput = options.reference_first_update_output.empty()
            ? automaticUpdateOutput : options.reference_first_update_output;
    }
    const std::size_t primaryBaseFeatureCount = primaryUpdateMap->Size();
    if (independentCoordinateMode && queryUpdateEnabled && !primaryUpdateIndex) {
        std::cerr << "[visual-localization] persistent monocular updates require a "
                     "compatible keyframe index to preserve trusted landmark identities"
                  << std::endl;
        return false;
    }
    // The immutable reference boundary survives successive map generations.
    // Size() would incorrectly classify a previously quarantined suffix as
    // original reference landmarks on the next scan.
    const std::size_t trustedReferenceBoundary = primaryUpdateIndex
        ? primaryUpdateIndex->ReferenceFeatureCount() : primaryBaseFeatureCount;
    const std::size_t referenceFeatureCount = featureMap.Size();

    // Keep the legacy belief generation paired with the exact input map.
    // Load before processing any images so a stale sidecar fails immediately.
    std::unique_ptr<ORB_SLAM3::FeatureMapBeliefAdapter> beliefAdapter;
    ORB_SLAM3::FeatureMapBeliefAdapter::Report beliefUpdateReport;
    std::vector<ORB_SLAM3::ObservationDelta::KeyFrameView> beliefViews;
    std::unordered_set<int> beliefViewFrameIndices;
    int lastBeliefViewFrame = -1000;
    ORB_SLAM3::VisualFeatureObservationVector anchoredTrackObservations;
    const bool anchoredTrackUpdate = !independentCoordinateMode &&
        EnvironmentInt("ROOM_MAPPING_ANCHORED_TRACK_UPDATE", 0) != 0;
    if (queryUpdateEnabled) {
        const std::string primaryInput = referenceFirstUpdateEnabled
            ? localizationFallbackArm.spec.feature_map_path : featureMapPath;
        const std::string inputBelief =
            ORB_SLAM3::FeatureMapBeliefAdapter::RepositoryPath(primaryInput);
        const std::string outputBelief =
            ORB_SLAM3::FeatureMapBeliefAdapter::RepositoryPath(primaryUpdateOutput);
        std::vector<std::pair<std::string, std::string>> outputs{
            {"updated map", primaryUpdateOutput},
            {"updated index", DefaultKeyframeIndexPath(primaryUpdateOutput)},
            {"updated belief repository", outputBelief},
            {"query report", reportPath},
            {"post-scan map alignment diagnostics", postScanAlignmentPath}};
        if (mapVioHistoryRequested) {
            outputs.emplace_back("Map-VIO history", mapVioHistoryPath);
        }
        if (!options.pnp_match_report.empty()) {
            outputs.emplace_back("PnP match report", options.pnp_match_report);
            outputs.emplace_back("PnP pose covariance report", pnpPoseReportPath);
        }
        const std::vector<std::pair<std::string, std::string>> inputs{
            {"input map", primaryInput},
            {"input index", DefaultKeyframeIndexPath(primaryInput)},
            {"input belief repository", inputBelief}};
        if (!CheckDistinctOutputPaths(outputs, &error) ||
            !CheckOutputInputPathCollisions(outputs, inputs, &error) ||
            !CheckOutputsOutsideInputDirectories(outputs, inputs, &error)) {
            std::cerr << "[visual-localization] update paths: " << error << std::endl;
            return false;
        }
        ORB_SLAM3::FeatureMapBeliefAdapter::Config beliefConfig;
        beliefConfig.robot_id = EnvironmentString(
            "ROOM_MAPPING_ROBOT_ID", beliefConfig.robot_id);
        beliefConfig.simple_whole_scan_fusion = simpleWholeScanUpdate;
        beliefConfig.enable_view_based_misses = simpleWholeScanUpdate ||
            !independentCoordinateMode;
        beliefAdapter.reset(new ORB_SLAM3::FeatureMapBeliefAdapter(beliefConfig));
        std::cout << "[visual-localization] belief robot_id="
                  << beliefConfig.robot_id << std::endl;
        if (!beliefAdapter->Load(inputBelief, *primaryUpdateMap, &error)) {
            std::cerr << "[visual-localization] belief repository load failed: "
                      << error << std::endl;
            return false;
        }
        std::cout << "[visual-localization] belief repository input: "
                  << inputBelief << " existing=" << fs::exists(inputBelief)
                  << std::endl;
    }

    // Lifecycle evidence carries feature indices produced by the localizer
    // that accepted the current image.  In the reference-first cascade those
    // indices may refer to the append-only fallback descendant, so they must
    // never be applied to the reference map by default.  A fallback write
    // target is explicit and owns both appended observations and lifecycle
    // state; without it the cascade remains read-only.
    const auto SelectLifecycleEvidenceMap =
        [&](ORB_SLAM3::VisualLocalizationSelectionSource source)
            -> ORB_SLAM3::VisualFeatureMap* {
        const ORB_SLAM3::VisualLocalizationEvidenceTarget target =
            ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
                options.reference_first_localization,
                referenceFirstUpdateEnabled, source);
        if (target ==
                ORB_SLAM3::VisualLocalizationEvidenceTarget::REFERENCE) {
            return &featureMap;
        }
        if (target ==
                ORB_SLAM3::VisualLocalizationEvidenceTarget::FALLBACK) {
            return primaryUpdateMap;
        }
        return nullptr;
    };
    const char* lifecycleUpdateTarget =
        ORB_SLAM3::VisualLocalizationEvidenceTargetName(
            ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
                options.reference_first_localization,
                referenceFirstUpdateEnabled,
                ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE));
    if (referenceFirstUpdateEnabled &&
        (primaryUpdateMap != localizationFallbackArm.feature_map.get() ||
         primaryUpdateIndex != localizationFallbackArm.keyframe_index.get())) {
        std::cerr << "[visual-localization] internal error: reference-first "
                     "updates are not bound to the loaded fallback map/index"
                  << std::endl;
        return false;
    }

    std::vector<LocalizationAbArm> localizationAbArms;
    localizationAbArms.reserve(options.localization_ab_maps.size());
    for (const LocalizationAbMapSpec& spec :
         options.localization_ab_maps) {
        LocalizationAbArm arm;
        arm.spec = spec;
        arm.feature_map.reset(new ORB_SLAM3::VisualFeatureMap());
        if (!ORB_SLAM3::VisualFeatureMap::Load(
                spec.feature_map_path, arm.feature_map.get(), &arm.camera,
                &error)) {
            std::cerr << "[visual-localization] localization A/B map load "
                         "failed for " << spec.label << ": " << error
                      << std::endl;
            return false;
        }
        if (CameraDifference(arm.camera, runtime.camera)) {
            std::cerr << "[visual-localization] warning: localization A/B "
                         "calibration differs for " << spec.label << std::endl;
        }
        const std::string armIndexPath =
            DefaultKeyframeIndexPath(spec.feature_map_path);
        if (options.keyframe_index && FileExists(armIndexPath)) {
            arm.keyframe_index.reset(new ORB_SLAM3::VisualKeyframeIndex());
            std::string indexError;
            if (ORB_SLAM3::VisualKeyframeIndex::Load(
                    armIndexPath, arm.keyframe_index.get(), &indexError) &&
                arm.keyframe_index->CompatibleWithFeatureMap(
                    *arm.feature_map)) {
                arm.keyframe_index_loaded = true;
            } else {
                if (indexError.empty()) {
                    indexError =
                        "sidecar fingerprint/count does not match feature map";
                }
                std::cerr << "[visual-localization] warning: localization A/B "
                             "index ignored for " << spec.label << ": "
                          << indexError << std::endl;
                arm.keyframe_index.reset();
            }
        } else if (options.keyframe_index) {
            std::cerr << "[visual-localization] warning: localization A/B "
                         "index not found for " << spec.label << ": "
                      << armIndexPath << std::endl;
        }
        arm.localizer.reset(new ORB_SLAM3::VisualLocalizer(
            *arm.feature_map, runtime.camera, localizerConfig,
            arm.keyframe_index_loaded ? arm.keyframe_index.get() : nullptr));
        std::cout << "[visual-localization] localization A/B arm loaded: label="
                  << spec.label << " features=" << arm.feature_map->Size()
                  << " indexed_prefix="
                  << (arm.keyframe_index_loaded
                          ? static_cast<long long>(
                                arm.keyframe_index->IndexedFeatureCount())
                          : -1LL)
                  << " path=" << spec.feature_map_path << std::endl;
        localizationAbArms.push_back(std::move(arm));
    }
    ORB_SLAM3::LocalizationStateMachine stateMachine(
        ORB_SLAM3::LocalizationStateMachineConfig{
            options.failures_to_fallback, options.successes_to_recover});

    if (!reportFile.parent_path().empty()) fs::create_directories(reportFile.parent_path());
    std::ofstream report(reportPath.c_str());
    if (!report.is_open()) {
        std::cerr << "[visual-localization] cannot open report: "
                  << reportPath << std::endl;
        return false;
    }
    report << "frame_index,timestamp,mode,pose_source,prior_map_label,"
              "prior_diagnostic_map_label,"
              "prior_fallback_attempted,reference_prior_accepted,"
              "reference_prior_rejection_reason,fallback_prior_solved,"
              "fallback_prior_accepted,fallback_prior_rejection_reason,"
              "fallback_localization_time_ms,slam_state,"
              "slam_metric_ready,slam_imu_initialized,slam_imu_ba1,"
              "slam_imu_ba2,slam_map_id,slam_coordinate_revision,"
              "slam_recovery_event,"
              "slam_recovery_epoch,slam_pose_jump_detected,"
              "slam_translation_step_m,slam_rotation_step_deg,"
              "bridge_reset,bridge_reset_reason,"
              "atlas_reference_installed,atlas_reference_invalidated,"
              "coordinate_reset_events,map_replacement_events,"
              "active_map_rebuild_events,"
              "coordinate_revision_events,initial_keyframe_changes,"
              "visual_recovery_resets,pose_jump_resets,snapshot_reset_events,"
              "metric_scale_reset_events,imu_ba2_reset_events,"
              "atlas_reference_invalidation_events,"
              "features,descriptor_matches,"
              "relaxed_reverse_ratio_attempted,"
              "relaxed_reverse_ratio_used,"
              "relaxed_reverse_ratio_matches,"
              "relaxed_reverse_ratio_inliers,"
              "relaxed_reverse_ratio_solved,"
              "relaxed_reverse_ratio_inlier_ratio,"
              "relaxed_reverse_ratio_reprojection_rmse_px,"
              "relaxed_reverse_ratio_spatial_coverage,"
              "relaxed_reverse_ratio_positive_depth_ratio,"
              "relaxed_reverse_ratio_image_grid_cells,"
              "relaxed_reverse_ratio_rejection_reason,"
              "inliers,inlier_ratio,"
              "reprojection_rmse_px,spatial_coverage,positive_depth_ratio,"
              "image_grid_cells,pose_information_valid,"
              "pose_translation_sigma_m,pose_rotation_sigma_rad,"
              "projection_tracking_attempted,projection_tracking_used,"
              "temporal_tracking_attempted,temporal_tracking_used,temporal_associations,"
              "projected_landmarks,projection_matches,"
              "projection_pose_jump_rejected,projection_translation_correction_m,"
              "projection_rotation_correction_deg,"
              "depth_samples,depth_inlier_ratio,prior_accepted,"
              "prior_rejection_reason,map_pose_valid,map_tx,map_ty,map_tz,"
              "map_qx,map_qy,map_qz,map_qw,"
              "map_pose_trusted,map_pose_provisional,"
              "local_vio_pose_valid,odom_tx,odom_ty,odom_tz,"
              "odom_qx,odom_qy,odom_qz,odom_qw,"
              "map_anchor_accepted,map_relative_factors,map_relative_rmse_m,"
              "map_vio_alignment_valid,map_vio_reprojection_factors,"
              "map_vio_rejected_reprojections,map_vio_current_reprojection_inliers,"
              "map_vio_reprojection_rmse_px,"
              "map_vio_cost_recovery,map_vio_step_scale,"
              "map_vio_startup_control,map_vio_startup_step_limited,"
              "map_vio_startup_multiview_landmarks,map_vio_startup_translation_limit_m,"
              "map_vio_startup_rotation_limit_rad,"
              "map_vio_initial_cost,map_vio_final_cost,"
              "map_vio_local_visual_factors,map_vio_unobservable_landmarks,"
              "map_vio_recycled_single_view_landmarks,"
              "map_vio_budget_rejected_local_observations,"
              "map_vio_skipped_retirement_multiview_landmarks,"
              "map_vio_prior_dimension,map_vio_prior_measurements,"
              "map_vio_retired_multiview_landmarks,map_vio_reopened_multiview_landmarks,"
              "map_vio_retired_multiview_pixels,map_vio_excluded_retired_multiview_pixels,"
              "map_vio_deferred_reopen_local_observations,"
              "map_vio_track_prior_factors,map_vio_track_prior_measurements,"
              "map_vio_final_reclassified_local_observations,map_vio_final_reclassification_passes,"
              "global_pose_prior_queued,global_pose_prior_consumed,"
              "global_pose_prior_accepted,global_pose_prior_optimized,"
              "global_pose_prior_applied,"
              "relative_map_constraint_queued,"
              "relative_map_constraint_consumed,"
              "relative_map_constraint_accepted,"
              "relative_map_constraint_optimized,"
              "relative_map_constraint_applied,"
              "relative_map_constraint_translation_residual_before_m,"
              "relative_map_constraint_translation_residual_after_m,"
              "relative_map_constraint_rotation_residual_before_rad,"
              "relative_map_constraint_rotation_residual_after_rad,"
              "relative_map_constraint_recovery_attempted,"
              "relative_map_constraint_recovery_applied,"
              "relative_map_constraint_previous_frame_id,"
              "relative_map_constraint_current_frame_id,"
              "pnp_slam_delta_tested,pnp_slam_delta_within_limit,"
              "pnp_slam_translation_delta_m,pnp_slam_rotation_delta_deg,"
              "pnp_slam_consistency_rejected,"
              "pose_fused_with_prior,"
              "map_update_eligible,"
              "bridge_state,bridge_valid,bridge_stable,"
              "bridge_can_propagate,bridge_frames_since_anchor,"
              "bridge_frames_since_propagation_anchor,"
              "bridge_anchor_accepted,bridge_anchor_rejected,"
              "bridge_rejection_reason,bridge_generation,bridge_window,"
              "bridge_translation_rmse_m,bridge_rotation_rmse_deg,"
              "bridge_scale_observable,bridge_scale_validated,"
              "bridge_estimated_scale,bridge_scale_mad,bridge_scale_pairs,"
              "bridge_scale_window,bridge_local_trajectory_span_m,"
              "bridge_prior_trajectory_span_m,"
              "bridge_validated_trajectory_usable,bridge_similarity_scale,"
              "bridge_similarity_rmse_m,stitched_motion_scale,"
              "retrieval_attempted,"
              "retrieval_candidates,retrieval_voted_features,"
              "retrieval_best_score,retrieval_fallback_exhaustive,"
              "keyframe_retrieval_attempted,keyframe_retrieval_candidates,"
              "keyframe_retrieval_voted_descriptors,"
              "keyframe_retrieval_selected_keyframes,"
              "keyframe_retrieval_best_score,"
              "keyframe_retrieval_fallback_landmark,"
              "keyframe_retrieval_query_descriptors,"
              "keyframe_coarse_index_attempted,"
              "keyframe_coarse_index_used,"
              "keyframe_coarse_index_candidate_rows,"
              "keyframe_appended_landmarks_considered,"
              "keyframe_appended_landmarks_voted,"
              "keyframe_appended_landmarks_selected,"
              "keyframe_route_records_considered,"
              "keyframe_route_records_with_votes,"
              "keyframe_route_records_selected,"
              "keyframe_appended_landmarks_keyframe_proposed,"
              "keyframe_appended_landmarks_direct_proposed,"
              "appended_landmark_boundary_known,indexed_feature_count,"
              "appended_landmark_matches,appended_landmark_inliers,"
              "reference_landmark_inliers,appended_landmark_inlier_ratio,"
              "query_time_ms,prior_localization_time_ms,"
              "slam_tracking_time_ms,"
              "global_retrieval_run,global_retrieval_scheduled,"
              "map_vio_optimization_performed,map_vio_pending_frames,"
              "map_vio_solve_time_ms,map_vio_graph_update_time_ms,"
              "map_vio_reused_vertices,map_vio_reused_factors,"
              "backend_synchronized,backend_local_mapping_idle,"
              "backend_loop_closing_idle,backend_wait_ms,"
              "backend_remaining_keyframes,"
              "backend_remaining_loop_keyframes,"
              "lifecycle_input_evidence,lifecycle_visible_evidence,"
              "lifecycle_matched_evidence,lifecycle_ignored_unobserved,"
              "lifecycle_temporally_suppressed,"
              "lifecycle_viewpoint_checked,"
              "lifecycle_viewpoint_compatible,"
              "lifecycle_viewpoint_suppressed,"
              "lifecycle_viewpoint_unknown,"
              "lifecycle_invalid_evidence,lifecycle_became_uncertain,"
              "lifecycle_became_obsolete,lifecycle_reactivated,"
              "lifecycle_newly_verified,"
              "lifecycle_viewpoint_ab_enabled,"
              "lifecycle_viewpoint_ab_suppressed,"
              "lifecycle_viewpoint_ab_became_uncertain,"
              "lifecycle_viewpoint_ab_became_obsolete,"
              "lifecycle_viewpoint_ab_reactivated,"
              "lifecycle_viewpoint_ab_newly_verified,"
              "global_map_optimization_path,"
              "global_map_optimization_observations,"
              "global_map_optimization_duplicate_slam_observations,"
              "global_map_optimization_reprojection_before_px,"
              "global_map_optimization_reprojection_after_px,"
              "global_map_optimization_translation_delta_m,"
              "global_map_optimization_rotation_delta_rad,"
              "keyframe_hypotheses_attempted,"
              "keyframe_hypotheses_tested,"
              "keyframe_hypotheses_accepted,"
              "keyframe_hypothesis_consensus_records,"
              "keyframe_hypothesis_consensus_used,"
              "keyframe_hypothesis_union_validated,"
              "keyframe_hypotheses_ambiguous,"
              "keyframe_hypothesis_winner_id";
    WriteTrackingFactorReportHeader(report);
    report << ",fixed_scale_imu_bootstrap,visual_metric_world_installed,"
              "fixed_scale_imu_ready,fixed_scale_update_ready,"
              "map_gravity_x,map_gravity_y,map_gravity_z\n";

    std::ofstream localizationAbReport;
    if (!options.localization_ab_report.empty()) {
        fs::path abReportFile(options.localization_ab_report);
        if (!abReportFile.parent_path().empty()) {
            fs::create_directories(abReportFile.parent_path());
        }
        localizationAbReport.open(options.localization_ab_report.c_str());
        if (!localizationAbReport.is_open()) {
            std::cerr << "[visual-localization] cannot open localization A/B "
                         "report: " << options.localization_ab_report
                      << std::endl;
            return false;
        }
        WriteLocalizationAbHeader(localizationAbReport);
    }

    std::ofstream pnpMatchReport;
    std::ofstream pnpPoseReport;
    if (!options.pnp_match_report.empty()) {
        fs::path pnpMatchReportFile(options.pnp_match_report);
        if (!pnpMatchReportFile.parent_path().empty()) {
            fs::create_directories(pnpMatchReportFile.parent_path());
        }
        pnpMatchReport.open(options.pnp_match_report.c_str());
        if (!pnpMatchReport.is_open()) {
            std::cerr << "[visual-localization] cannot open PnP match report: "
                      << options.pnp_match_report << std::endl;
            return false;
        }
        pnpMatchReport.imbue(std::locale::classic());
        pnpMatchReport << std::setprecision(std::numeric_limits<double>::max_digits10);
        WritePnPMatchHeader(pnpMatchReport);
        pnpPoseReport.open(pnpPoseReportPath.c_str());
        if (!pnpPoseReport.is_open()) {
            std::cerr << "[visual-localization] cannot open PnP pose covariance report: "
                      << pnpPoseReportPath << std::endl;
            return false;
        }
        pnpPoseReport.imbue(std::locale::classic());
        pnpPoseReport << std::setprecision(std::numeric_limits<double>::max_digits10);
        WritePnPPoseHeader(pnpPoseReport);
        if (!pnpMatchReport.good() || !pnpPoseReport.good()) {
            std::cerr << "[visual-localization] cannot write PnP report headers" << std::endl;
            return false;
        }
    }

    const ORB_SLAM3::System::eSensor sensor = SensorFor(options);
    std::cout << "[visual-localization] query: sensor="
              << (options.imu.empty()
                      ? (options.depth.empty() ? "monocular" : "RGB-D")
                      : (options.depth.empty() ? "monocular-inertial"
                                               : "RGB-D-inertial"))
              << " feature_map=" << featureMap.Size()
              << " projection_tracking="
              << (options.projection_tracking ? 1 : 0)
              << " projection_search_radius_px="
              << options.projection_search_radius_px
              << " localization_ab_arms=" << localizationAbArms.size()
              << " localization_ab_rng_isolated="
              << (!localizationAbArms.empty() ? 1 : 0)
              << " pnp_slam_max_translation_m="
              << options.pnp_slam_max_translation_delta_m
              << " pnp_slam_max_rotation_deg="
              << options.pnp_slam_max_rotation_delta_deg
              << " pnp_window_size=" << options.pnp_window_size
              << " pnp_window_max_translation_m="
              << options.pnp_window_max_translation_residual_m
              << " pnp_window_max_rotation_deg="
              << options.pnp_window_max_rotation_residual_deg
              << " deterministic_step="
              << (options.deterministic_step ? 1 : 0)
              << " deterministic_step_timeout_ms="
              << options.deterministic_step_timeout_ms
              << " fixed_scale_imu_bootstrap="
              << (fixedScaleImuBootstrap ? 1 : 0)
              << " frames=" << inputInfo.FrameCount()
              << " effective_size=" << runtime.camera.width << "x"
              << runtime.camera.height << std::endl;
    ORB_SLAM3::System slam(vocabularyPath, settingsPath, sensor, false,
                           0, std::string(), options.atlas_load);
    slam.SetKeepLocalTrackAfterLoss(independentCoordinateMode);
    const bool nativeMapBackendEnabled = independentCoordinateMode &&
        EnvironmentInt("ROOM_MAPPING_NATIVE_MAP_BACKEND", 1) != 0;
    const bool onlineMapVioEnabled = independentCoordinateMode && !nativeMapBackendEnabled &&
        EnvironmentInt("ROOM_MAPPING_ONLINE_MAP_VIO", 1) != 0;
    const bool priorMapObservationsEnabled = nativeMapBackendEnabled || onlineMapVioEnabled;
    // Coordinate semantics must not depend on whether the optional local
    // optimization backend is enabled. IMU queries always keep SLAM in its
    // own odometry world; the backend only optimizes and exports relative
    // map constraints.
    const bool mapVioExclusive = independentCoordinateMode;
    const bool mapVioRequested = independentMapVioBackendEnabled &&
        !priorMapObservationsEnabled;
    // The independent local VIO trajectory is the sole continuous SLAM
    // output. Map localization remains a separate global pose stream.
    std::unique_ptr<ORB_SLAM3::MapVioBackend> mapVioBackend;
    ORB_SLAM3::MapVioBackend::Config mapVioConfig;
    if (mapVioRequested) {
        mapVioConfig.calibration = slam.GetImuCalibration();
        mapVioConfig.camera = slam.GetTrackingCamera();
        mapVioConfig.window_size = static_cast<std::size_t>(std::max(
            2, EnvironmentInt("ROOM_MAPPING_MAP_VIO_WINDOW", 8)));
        mapVioConfig.maximum_active_anchors = static_cast<std::size_t>(std::max(
            2, EnvironmentInt("ROOM_MAPPING_MAP_VIO_MAX_ANCHORS", 8)));
        mapVioConfig.iterations = std::max(
            1, EnvironmentInt("ROOM_MAPPING_MAP_VIO_ITERATIONS", 6));
        mapVioConfig.minimum_anchor_inliers = std::max(
            4, EnvironmentInt("ROOM_MAPPING_MAP_VIO_MIN_INLIERS", 20));
        mapVioConfig.minimum_anchor_frame_gap = static_cast<std::size_t>(
            std::max(1, EnvironmentInt(
                "ROOM_MAPPING_MAP_VIO_MIN_ANCHOR_GAP", 8)));
        mapVioConfig.map_translation_sigma_floor_m = EnvironmentFloat(
            "ROOM_MAPPING_MAP_VIO_TRANSLATION_SIGMA_FLOOR_M",
            static_cast<float>(mapVioConfig.map_translation_sigma_floor_m));
        mapVioConfig.map_rotation_sigma_floor_rad = EnvironmentFloat(
            "ROOM_MAPPING_MAP_VIO_ROTATION_SIGMA_FLOOR_RAD",
            static_cast<float>(mapVioConfig.map_rotation_sigma_floor_rad));
        mapVioConfig.map_relative_huber_delta = EnvironmentFloat(
            "ROOM_MAPPING_MAP_VIO_MAP_HUBER_DELTA",
            static_cast<float>(mapVioConfig.map_relative_huber_delta));
        if (!mapVioConfig.calibration.mbIsSet || !mapVioConfig.camera) {
            std::cerr << "[visual-localization] Map-VIO was requested, but "
                         "live IMU calibration/camera is unavailable" << std::endl;
            slam.Shutdown();
            return false;
        } else if (!std::isfinite(
                       mapVioConfig.map_translation_sigma_floor_m) ||
                   mapVioConfig.map_translation_sigma_floor_m <= 0.0 ||
                   !std::isfinite(mapVioConfig.map_rotation_sigma_floor_rad) ||
                   mapVioConfig.map_rotation_sigma_floor_rad <= 0.0 ||
                   !std::isfinite(mapVioConfig.map_relative_huber_delta) ||
                   mapVioConfig.map_relative_huber_delta <= 0.0) {
            std::cerr << "[visual-localization] Map-VIO relative-factor "
                         "noise/robust settings must be finite and positive"
                      << std::endl;
            slam.Shutdown();
            return false;
        } else {
            mapVioBackend.reset(new ORB_SLAM3::MapVioBackend(mapVioConfig));
            std::cout << "[visual-localization] continuous local VIO backend enabled: "
                      << "window=" << mapVioConfig.window_size
                      << " max_anchors=" << mapVioConfig.maximum_active_anchors
                      << " iterations=" << mapVioConfig.iterations
                      << " relative_map_constraints=1"
                      << " map_translation_sigma_floor_m="
                      << mapVioConfig.map_translation_sigma_floor_m
                      << " map_rotation_sigma_floor_rad="
                      << mapVioConfig.map_rotation_sigma_floor_rad
                      << " map_relative_huber_delta="
                      << mapVioConfig.map_relative_huber_delta
                      << " map_alignment=disabled" << std::endl;
        }
    }
    bool mapVioPoseValid = false;
    ORB_SLAM3::MapVioBackend::Result mapVioResult;
    // Keep the optimized odometry trajectory for every accepted local
    // segment. The backend resets on local-coordinate changes, so the query
    // owns this copy across resets and writes it once the scan ends. It is
    // deliberately independent of persistent-map coordinates.
    MapVioTrajectoryRows mapVioHistoryRows;
    // Retain visual-metric frames while the fixed-scale initializer is still
    // auditing IMU observability. These value-only inputs are replayed into a
    // fresh backend only after the initializer has committed successfully.
    MapVioBootstrapFrames mapVioBootstrapFrames;
    int mapVioLastFrame = -1;
    uint64_t mapVioSegmentMapId = std::numeric_limits<uint64_t>::max();
    uint64_t mapVioSegmentRevision = std::numeric_limits<uint64_t>::max();
    uint64_t mapVioSegmentRecoveryEpoch = std::numeric_limits<uint64_t>::max();
    std::size_t mapVioAcceptedFrames = 0;
    std::size_t mapVioRejectedFrames = 0;
    std::size_t mapVioBootstrapWindowResets = 0;
    if (!options.atlas_load.empty()) {
        const std::vector<ORB_SLAM3::Map*> loadedAtlasMaps =
            slam.GetAllMaps();
        std::cout << "[visual-localization] prior Atlas loaded: maps="
                  << loadedAtlasMaps.size();
        for (ORB_SLAM3::Map* loadedMap : loadedAtlasMaps) {
            if (!loadedMap) continue;
            std::cout << " id=" << loadedMap->GetId()
                      << ":kfs=" << loadedMap->KeyFramesInMap()
                      << ":mps=" << loadedMap->MapPointsInMap();
        }
        std::cout << std::endl;
        if (loadedAtlasMaps.size() < 2) {
            std::cerr << "[visual-localization] loading an Atlas for query "
                         "did not produce a prior map and a new active map"
                      << std::endl;
            slam.Shutdown();
            return false;
        }
    }
    if (options.deterministic_step &&
        !slam.BeginDeterministicStep(
            options.deterministic_step_timeout_ms)) {
        std::cerr << "[visual-localization] cannot establish initial "
                     "deterministic backend barrier" << std::endl;
        slam.Shutdown();
        return false;
    }

    int sourceFrame = 0;
    int processed = 0;
    LocalSlamTrajectoryRows localSlamTrajectoryRows;
    OnlineLocalVioSegments onlineLocalVioSegments;
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> onlineSegmentGenerations;
    std::size_t onlineMapObservationsQueued = 0;
    std::size_t onlineMapObservationsRejected = 0;
    std::size_t onlineMapVioFrames = 0;
    if (independentCoordinateMode && !options.slam_trajectory_output.empty()) {
        localSlamTrajectoryRows.reserve(inputInfo.FrameCount());
    }
    int skippedRgb = 0;
    int skippedDepth = 0;
    int priorAcceptedCount = 0;
    int projectionTrackingAttemptedCount = 0;
    int projectionTrackingUsedCount = 0;
    int temporalTrackingAttemptedCount = 0;
    int temporalTrackingUsedCount = 0;
    int globalRetrievalRunCount = 0;
    int globalRetrievalSkippedCount = 0;
    int retrievalRequestedCount = 0;
    int retrievalCandidateCount = 0;
    int retrievalFallbackCount = 0;
    int keyframeRetrievalAttemptedCount = 0;
    int keyframeRetrievalCandidateCount = 0;
    int keyframeRetrievalFallbackCount = 0;
    int alignedFallbackCount = 0;
    int provisionalAlignedFallbackCount = 0;
    int localFallbackCount = 0;
    int noPoseCount = 0;
    int referenceSupportUpdateRejectedCount = 0;
    std::size_t backendSynchronizedFrames = 0;
    std::size_t backendUnsynchronizedFrames = 0;
    double backendWaitTotalMs = 0.0;
    int backendMaximumRemainingKeyframes = 0;
    int backendMaximumRemainingLoopKeyframes = 0;
    bool deterministicBarrierFailed = false;
    std::string previousMode =
        ORB_SLAM3::VisualLocalizationStateName(stateMachine.State());
    int stateTransitions = 0;
    const ORB_SLAM3::VisualFeatureLifecycleConfig lifecycleConfig{
        options.lifecycle_failures_to_uncertain,
        options.lifecycle_failures_to_obsolete,
        options.lifecycle_successes_to_reactivate,
        options.lifecycle_minimum_failure_frame_gap,
        options.lifecycle_viewpoint_gate,
        options.lifecycle_max_viewpoint_angle_deg};
    ORB_SLAM3::VisualFeatureLifecycleConfig lifecycleViewpointAbConfig =
        lifecycleConfig;
    lifecycleViewpointAbConfig.require_viewpoint_compatibility =
        !lifecycleConfig.require_viewpoint_compatibility;
    std::unique_ptr<ORB_SLAM3::VisualFeatureMap> lifecycleViewpointAbMap;
    if (!options.lifecycle_viewpoint_ab_output.empty()) {
        // Clone before either lifecycle policy sees a query frame. Both maps
        // later receive the exact same accepted-pose evidence and audited
        // append observations; only the miss policy differs.
        lifecycleViewpointAbMap.reset(
            new ORB_SLAM3::VisualFeatureMap(featureMap));
    }
    const ORB_SLAM3::VisualLandmarkGeometryConfig landmarkGeometryConfig =
        MakeLandmarkGeometryConfig(options);
    ORB_SLAM3::VisualLandmarkGeometryReport fallbackGeometryTotals;
    const uint32_t lifecycleSourceId = LifecycleSourceId(inputPath);
    ORB_SLAM3::VisualFeatureLifecycleReport lifecycleTotals;
    ORB_SLAM3::VisualFeatureLifecycleReport lifecycleViewpointAbTotals;
    enum class LifecycleReportBucket {
        PRIMARY,
        VIEWPOINT_AB,
        NONE
    };
    struct PendingLifecycleTarget {
        ORB_SLAM3::VisualFeatureMap* target = nullptr;
        std::size_t evidence_count = 0;
    };
    std::vector<PendingLifecycleTarget> pendingLifecycleTargets;
    std::unordered_map<ORB_SLAM3::VisualFeatureMap*,
                       std::unique_ptr<ORB_SLAM3::VisualFeatureMap>>
        lifecyclePreviewMaps;
    std::size_t deferredLifecycleEvidenceCount = 0;
    const auto AccumulateLifecycleReport = [](
        const ORB_SLAM3::VisualFeatureLifecycleReport& frame,
        ORB_SLAM3::VisualFeatureLifecycleReport* total) {
        if (!total) return;
        total->input_evidence += frame.input_evidence;
        total->visible_evidence += frame.visible_evidence;
        total->matched_evidence += frame.matched_evidence;
        total->ignored_unobserved += frame.ignored_unobserved;
        total->temporally_suppressed += frame.temporally_suppressed;
        total->viewpoint_checked += frame.viewpoint_checked;
        total->viewpoint_compatible += frame.viewpoint_compatible;
        total->viewpoint_suppressed += frame.viewpoint_suppressed;
        total->viewpoint_unknown += frame.viewpoint_unknown;
        total->invalid_evidence += frame.invalid_evidence;
        total->became_uncertain += frame.became_uncertain;
        total->became_obsolete += frame.became_obsolete;
        total->reactivated += frame.reactivated;
        total->newly_verified += frame.newly_verified;
    };
    const auto QueueLifecycleEvidence = [
        &pendingLifecycleTargets, &lifecyclePreviewMaps,
        &deferredLifecycleEvidenceCount, &lifecycleTotals,
        &lifecycleViewpointAbTotals, &AccumulateLifecycleReport,
        simpleWholeScanUpdate](
            ORB_SLAM3::VisualFeatureMap* target,
            ORB_SLAM3::VisualFeatureLifecycleEvidenceVector evidence,
            const ORB_SLAM3::VisualFeatureLifecycleConfig& config,
            ORB_SLAM3::VisualFeatureLifecycleReport* previewReport,
            LifecycleReportBucket reportBucket,
            std::string* queueError) -> bool {
        if (previewReport) {
            *previewReport = ORB_SLAM3::VisualFeatureLifecycleReport();
        }
        if (simpleWholeScanUpdate || !target || evidence.empty()) return true;

        // Stage every frame's evidence on a private map copy. This preserves
        // chronological lifecycle semantics and diagnostics without storing
        // all frame evidence or changing the map used by localization.
        std::unique_ptr<ORB_SLAM3::VisualFeatureMap>& preview =
            lifecyclePreviewMaps[target];
        if (!preview) {
            preview.reset(new ORB_SLAM3::VisualFeatureMap(*target));
        }
        ORB_SLAM3::VisualFeatureLifecycleReport localReport;
        ORB_SLAM3::VisualFeatureLifecycleReport* appliedReport =
            previewReport ? previewReport : &localReport;
        if (!preview->ApplyLifecycleEvidence(
                evidence, config, appliedReport, queueError)) {
            return false;
        }
        if (reportBucket == LifecycleReportBucket::PRIMARY) {
            AccumulateLifecycleReport(*appliedReport, &lifecycleTotals);
        } else if (reportBucket == LifecycleReportBucket::VIEWPOINT_AB) {
            AccumulateLifecycleReport(
                *appliedReport, &lifecycleViewpointAbTotals);
        }
        deferredLifecycleEvidenceCount += evidence.size();
        const auto alreadyQueued = std::find_if(
            pendingLifecycleTargets.begin(), pendingLifecycleTargets.end(),
            [target](const PendingLifecycleTarget& item) {
                return item.target == target;
            });
        if (alreadyQueued == pendingLifecycleTargets.end()) {
            PendingLifecycleTarget pending;
            pending.target = target;
            pending.evidence_count = evidence.size();
            pendingLifecycleTargets.push_back(std::move(pending));
        } else {
            alreadyQueued->evidence_count += evidence.size();
        }
        return true;
    };
    const ORB_SLAM3::SessionSubmapConfig sessionSubmapConfig =
        MakeSessionSubmapConfig(options);
    ORB_SLAM3::SessionSubmapAccumulator sessionSubmaps(
        sessionSubmapConfig);
    ORB_SLAM3::ExplorationSubmap explorationSubmap;
    std::unique_ptr<ORB_SLAM3::SessionSubmapAccumulator>
        alternateSessionSubmaps;
    if (options.session_local_anchor_ab) {
        ORB_SLAM3::SessionSubmapConfig alternateConfig =
            sessionSubmapConfig;
        alternateConfig.local_anchor_refinement =
            !sessionSubmapConfig.local_anchor_refinement;
        alternateConfig.local_anchor_pose_graph =
            alternateConfig.local_anchor_refinement &&
            sessionSubmapConfig.local_anchor_pose_graph;
        alternateSessionSubmaps.reset(
            new ORB_SLAM3::SessionSubmapAccumulator(alternateConfig));
    }
    const std::size_t maximumObservationsPerFrame = 512;
    DeferredUpdateFrameVector deferredUpdateFrames;
    std::size_t deferredObservationCount = 0;
    FinalizedUpdateReplayReport finalizedReplayReport;
    FinalizedBridgeTrace finalizedBridgeTrace;
    std::string finalizedBridgeTracePath;
    FinalizedUpdateReplayReport finalizedSimilarityReplayReport;
    FinalizedBridgeTrace finalizedSimilarityBridgeTrace;
    std::string finalizedSimilarityBridgeTracePath;
    bool finalizedSimilaritySharedInputVerified = false;
    // Capturing the exploration sidecar is also a finalized replay input.
    // Keep it independent of map-update permission: unanchored local frames
    // must survive until a posterior registration pass can connect them.
    ORB_SLAM3::VisualFeatureObservationVector finalizedExplorationObservations;
    ORB_SLAM3::ExplorationSubmapObservationReport
        finalizedExplorationObservationReport;
    ORB_SLAM3::RetroactiveSubmapResult retroactiveRegistration;
    ORB_SLAM3::RetroactiveObservationReport retroactiveObservationReport;
    ORB_SLAM3::VisualFeatureObservationVector retroactiveObservations;
    ORB_SLAM3::VisualFeatureObservationVector postScanMapObservations;
    PostScanMapAlignmentRecordVector postScanMapAlignmentRecords;
    std::unordered_map<uint64_t, std::vector<
        ORB_SLAM3::PostScanMapAlignmentAdapter::LandmarkCorrespondence>>
        postScanCorrespondencesByMap;
    std::unordered_map<uint64_t,
        ORB_SLAM3::PostScanTrustedValidation::TrustedViewVector>
        postScanTrustedViewsByMap;
    ORB_SLAM3::PostScanTrustedValidation::TrustedViewVector
        postScanTrustedViews;
    ORB_SLAM3::PostScanAppearanceUpdate::FrameVector postScanAppearanceFrames;
    ORB_SLAM3::PostScanReferenceChangeAudit::FrameVector postScanReferenceFrames;
    ORB_SLAM3::PostScanReferenceChangeAudit::Result postScanReferenceAudit;
    ORB_SLAM3::FeatureMapBeliefAdapter::Report postScanReferenceMerge;
    ORB_SLAM3::PostScanAppearanceUpdate::Result postScanAppearanceAudit;
    ORB_SLAM3::FeatureMapBeliefAdapter::Report postScanAppearanceMerge;
    ORB_SLAM3::VisualFeatureObservationAssociationVector appearanceAssociations;
    bool appearanceAuditPassed = false;
    bool appearanceOnlyCommitted = false;
    bool referenceMaintenanceCommitted = false;
    const std::string appearanceAuditPath = reportPath + ".post_scan_appearance_audit.csv";
    const std::string referenceAuditPath = reportPath + ".post_scan_reference_change_audit.csv";
    const std::string referenceFramesPath = reportPath + ".post_scan_reference_frames.yaml";
    std::size_t retroactiveBeliefViewsAdded = 0;
    bool retroactiveRegistrationAvailable = false;
    if (finalizedBridgeReplayEnabled) {
        finalizedBridgeTracePath =
            (reportFile.parent_path() /
             fs::path(reportFile.stem().string() +
                      "_finalized_bridge.csv")).string();
        if (!options.finalized_similarity_ab_output.empty()) {
            finalizedSimilarityBridgeTracePath =
                (reportFile.parent_path() /
                 fs::path(reportFile.stem().string() +
                          "_finalized_similarity_bridge.csv")).string();
        }
    }
    ORB_SLAM3::GlobalAnchorEstimator bridge(
        MakeGlobalAnchorConfig(options));
    const bool visualBootstrapEnabled = !independentCoordinateMode &&
        (fixedScaleImuBootstrap ||
         EnvironmentInt("ROOM_MAPPING_VISUAL_BOOTSTRAP_PRIORS", 0) != 0);
    ORB_SLAM3::GlobalAnchorConfig visualBootstrapConfig = MakeGlobalAnchorConfig(options);
    visualBootstrapConfig.allow_pre_metric_similarity = true;
    visualBootstrapConfig.minimum_scale_baseline_m = 0.01f;
    visualBootstrapConfig.minimum_anchors = 5;
    visualBootstrapConfig.window_size = std::max<std::size_t>(8, visualBootstrapConfig.window_size);
    ORB_SLAM3::GlobalAnchorEstimator visualBootstrap(visualBootstrapConfig);
    bool visualBootstrapFrozen = false;
    Sophus::SE3f visualBootstrapMapFromLocal;
    float visualBootstrapScale = 1.0f;
    uint64_t visualBootstrapMapId = std::numeric_limits<uint64_t>::max();
    uint64_t visualBootstrapRevision = std::numeric_limits<uint64_t>::max();
    uint64_t visualBootstrapRecoveryEpoch = std::numeric_limits<uint64_t>::max();
    std::size_t visualBootstrapPriors = 0;
    bool visualMetricWorldInstalled = false;
    std::size_t visualMetricWorldInstallations = 0;
    std::size_t fixedScaleImuReadyTransitions = 0;
    // Readiness is a property of one Atlas map *and* one coordinate
    // generation.  A map id can survive a coordinate reset, so a set keyed
    // only by map id would incorrectly allow metric SE(3) registration after
    // the map had been re-expressed in a new frame.
    std::unordered_map<uint64_t, uint64_t> fixedScaleImuReadyMapRevisions;
    std::size_t visualMetricWorldPendingImuFrames = 0;
    std::size_t visualMetricWorldInstallFailures = 0;
    std::size_t visualMetricRecoveryMapRestartAttempts = 0;
    std::size_t visualMetricRecoveryMapRestarts = 0;
    std::size_t fixedScaleImuAttempts = 0;
    std::size_t fixedScaleImuRejections = 0;
    int lastFixedScaleImuAttemptFrame = -10;
    std::unordered_set<int> fixedScaleAuditedFrames;
    std::size_t bridgeAcceptedAnchors = 0;
    std::size_t bridgeRejectedAnchors = 0;
    std::size_t bridgeStableFrames = 0;
    std::size_t bridgeScaleObservableFrames = 0;
    std::size_t bridgeScaleValidatedFrames = 0;
    std::size_t validatedSimilarityFallbackFrames = 0;
    std::size_t bridgeGenerationResets = 0;
    std::size_t localMapResets = 0;
    // Keep the broad reset count for backwards-compatible reports, but also
    // expose the causes separately.  A coordinate revision is not the same
    // event as replacing/clearing the active map, and an atlas invalidation
    // is meaningful only when an atlas reference had already been installed.
    std::size_t coordinateResetEvents = 0;
    std::size_t mapReplacementEvents = 0;
    std::size_t activeMapRebuildEvents = 0;
    std::size_t coordinateRevisionEvents = 0;
    std::size_t initialKeyframeChanges = 0;
    std::size_t visualRecoveryResets = 0;
    std::size_t poseJumpResets = 0;
    std::size_t snapshotResetEvents = 0;
    std::size_t metricScaleResetEvents = 0;
    std::size_t imuBa2ResetEvents = 0;
    std::size_t atlasReferenceInvalidationEvents = 0;
    std::size_t metricReadyFrames = 0;
    std::size_t imuInitializedFrames = 0;
    std::size_t imuBa1Frames = 0;
    std::size_t imuBa2Frames = 0;
    std::size_t imuBa2CoordinateResets = 0;
    std::size_t slamRecoveryBridgeResets = 0;
    std::size_t slamPoseJumpBridgeResets = 0;
    std::size_t globalPosePriorQueued = 0;
    std::size_t globalPosePriorRejected = 0;
    std::size_t globalPosePriorConsumed = 0;
    std::size_t globalPosePriorAcceptedByTracking = 0;
    std::size_t globalPosePriorOptimized = 0;
    std::size_t globalPosePriorApplied = 0;
    std::size_t globalPosePriorTemporalRejected = 0;
    std::size_t pnpSlamConsistencyRejected = 0;
    std::size_t relativeConstraintQueued = 0;
    std::size_t relativeConstraintRejected = 0;
    std::size_t relativeConstraintConsumed = 0;
    std::size_t relativeConstraintAccepted = 0;
    std::size_t relativeConstraintOptimized = 0;
    std::size_t relativeConstraintApplied = 0;
    // Relative map factors are intentionally formed from a stable anchor,
    // rather than replacing the anchor on every successful scene match.  The
    // counters below make the policy visible in the end-of-run diagnostics.
    std::size_t relativeAnchorInitializations = 0;
    std::size_t relativeAnchorRefreshes = 0;
    std::size_t relativeAnchorBaselineSuppressed = 0;
    std::size_t relativeConstraintRecoveryAttempted = 0;
    std::size_t relativeConstraintRecoveryApplied = 0;
    std::size_t atlasReferenceInvalidations = 0;
    uint64_t previousVisualRecoveryEpoch = 0;
    bool visualRecoveryEpochInitialized = false;
    bool previousSlamPoseValid = false;
    Sophus::SE3f previousSlamCameraFromLocal;
    int previousSlamFrameIndex = -1;
    double previousSlamTimestamp = -1.0;
    // Last reliable prior-map match retained only as a local relative-factor
    // anchor.  The stored local pose is a snapshot from Tracker; no
    // map-to-local transform is formed or published.
    bool relativeAnchorValid = false;
    long long relativeAnchorFrameId = -1;
    Sophus::SE3f relativeAnchorCameraFromMap;
    Sophus::SE3f relativeAnchorCameraFromLocal;
    Eigen::Matrix<double, 6, 6> relativeAnchorCovariance =
        Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 6, 6> relativeAnchorInformation =
        Eigen::Matrix<double, 6, 6>::Identity();
    int relativeAnchorInliers = 0;
    double relativeAnchorReprojectionRmse =
        std::numeric_limits<double>::quiet_NaN();
    std::string relativeAnchorMapLabel;
    unsigned long relativeAnchorMapId =
        std::numeric_limits<unsigned long>::max();
    uint64_t relativeAnchorCoordinateRevision =
        std::numeric_limits<uint64_t>::max();
    uint64_t relativeAnchorRecoveryEpoch =
        std::numeric_limits<uint64_t>::max();
    const std::size_t relativeAnchorMinimumFrameGap = static_cast<std::size_t>(
        std::max(1, EnvironmentInt("ROOM_MAPPING_RELATIVE_ANCHOR_MIN_GAP", 8)));
    const float relativeAnchorMinimumTranslationM = std::max(
        0.0f, EnvironmentFloat(
            "ROOM_MAPPING_RELATIVE_ANCHOR_MIN_TRANSLATION_M", 0.25f));
    const float relativeAnchorMinimumRotationRad = std::max(
        0.0f, EnvironmentFloat(
            "ROOM_MAPPING_RELATIVE_ANCHOR_MIN_ROTATION_DEG", 8.0f)) *
        0.01745329251994329577f;
    std::cout << "[visual-localization] relative-anchor policy: min_gap="
              << relativeAnchorMinimumFrameGap
              << " min_translation_m=" << relativeAnchorMinimumTranslationM
              << " min_rotation_deg="
              << relativeAnchorMinimumRotationRad * 57.29577951308232f
              << " (anchor held until baseline is reached)" << std::endl;
    // A RECENTLY_LOST tracker can report an implausible local step on every
    // subsequent frame while it is recovering.  Treat that run as one
    // coordinate boundary; repeatedly resetting the bridge would fragment
    // the archived trajectory into one-frame segments.
    bool previousSlamPoseJumpDetected = false;
    ORB_SLAM3::Map* previousSlamMap = nullptr;
    unsigned long previousSlamMapId =
        std::numeric_limits<unsigned long>::max();
    uint64_t previousSlamCoordinateRevision = 0;
    ORB_SLAM3::Map* currentLocalMapPointer = nullptr;
    unsigned long currentLocalMapId =
        std::numeric_limits<unsigned long>::max();
    unsigned long currentLocalMapInitKfId =
        std::numeric_limits<unsigned long>::max();
    uint64_t currentLocalCoordinateRevision = 0;
    bool localCoordinateRevisionInitialized = false;
    bool previousMetricReady = false;
    bool previousImuBa2 = false;
    // Continuous trajectory used for reporting/visualization.  When SLAM is
    // temporarily running without a stable bridge, propagate its relative
    // motion from the last global pose instead of exposing a disconnected
    // local coordinate system.
    bool stitchedPoseValid = false;
    Sophus::SE3f stitchedCameraFromMap;
    float stitchedLocalMotionScale = 1.0f;
    bool stitchedPreviousLocalValid = false;
    Sophus::SE3f stitchedPreviousCameraFromLocal;
    unsigned long stitchedPreviousMapId =
        std::numeric_limits<unsigned long>::max();
    int stitchedPreviousFrameIndex = -1;
    // In the fixed-scale path this ready flag follows the visual installation
    // only after a real IMU solve. The separate visual-world marker allows
    // pure visual priors while the inertial states are still pending.
    bool atlasReferenceInstalled = false;
    ORB_SLAM3::Map* atlasReferenceMap = nullptr;
    unsigned long atlasReferenceMapId =
        std::numeric_limits<unsigned long>::max();
    std::size_t atlasReferenceInstallations = 0;
    // ORB-SLAM3's inertial world cannot absorb a scale change without
    // reinitializing gravity, velocities, and preintegrations.  Installing a
    // bridge with a non-unit scale would therefore leave the Atlas and the
    // incoming map priors in different metric worlds. The legacy path keeps
    // its bridge until scale is close to one; the fixed-scale path explicitly
    // resets and resolves its inertial state after full Sim(3) installation.
    const float atlasInstallScaleTolerance = std::max(
        0.0f, EnvironmentFloat("ROOM_MAPPING_ATLAS_INSTALL_SCALE_TOLERANCE",
                                0.02f));
    bool latestReferencePriorValid = false;
    int latestReferenceRecoveryGap = 0;
    Sophus::SE3f latestReferenceCameraFromMap;
    bool projectionRecoveryPoseValid = false;
    Sophus::SE3f projectionRecoveryCameraFromMap;
    bool projectionMotionValid = false;
    Sophus::SE3f projectionRelativeMapMotion;
    ORB_SLAM3::PoseWindowConfig poseWindowConfig;
    poseWindowConfig.window_size = static_cast<std::size_t>(
        std::max(2, options.pnp_window_size));
    ORB_SLAM3::PoseWindowOptimizer pnpWindow(poseWindowConfig);
    const auto localizationLoopStartTime = std::chrono::steady_clock::now();
    InputFrame rgb;
    while ((endFrame < 0 || sourceFrame < endFrame) &&
           inputInfo.ReadNext(rgb)) {
        sourceFrame = rgb.index + 1;
        if (rgb.index < startFrame) continue;
        if (!IsUsableRgb(rgb.image)) {
            ++skippedRgb;
            continue;
        }

        const double timestamp = timestamps.empty()
            ? rgb.timestamp
            : timestamps[static_cast<std::size_t>(rgb.index)];
        if (!std::isfinite(timestamp)) {
            std::cerr << "[visual-localization] invalid timestamp at frame "
                      << rgb.index << std::endl;
            continue;
        }

        InputFrame depth;
        cv::Mat depthMeters;
        if (!options.depth.empty()) {
            if (!depthInfo.ReadAt(rgb.index, depth) ||
                !IsUsableDepth(depth.image, rgb.image.size())) {
                ++skippedDepth;
                continue;
            }
            depthMeters = PrepareDepthMeters(depth.image, runtime);
        }

        const cv::Mat gray = PrepareGray(rgb.image, runtime);
        if (gray.empty()) {
            ++skippedRgb;
            continue;
        }
        const auto frameStartTime = std::chrono::steady_clock::now();
        // Prepare the observations with the extractor that the next SLAM
        // frame will actually use. Monocular initialization deliberately uses
        // a 5x extractor, so using the localizer's independent extractor here
        // would give PnP and SLAM different feature identities.
        ORB_SLAM3::MonocularFrameFeatures preparedFeatures;
        ORB_SLAM3::VisualQueryFeatures queryFeatures;
        std::string queryFeatureError;
        bool queryFeaturesReady = false;
        if (options.depth.empty()) {
            queryFeaturesReady = slam.PrepareMonocularFeatures(
                rgb.image, timestamp, &preparedFeatures);
            if (queryFeaturesReady) {
                queryFeatures.keypoints = preparedFeatures.keypoints;
                queryFeatures.descriptors = preparedFeatures.descriptors;
                queryFeatures.image_width = preparedFeatures.image_width;
                queryFeatures.image_height = preparedFeatures.image_height;
            } else {
                queryFeatureError = "slam_feature_preparation_failed";
            }
        } else {
            queryFeaturesReady = localizer.ExtractQueryFeatures(
                gray, &queryFeatures, &queryFeatureError);
        }
        const double featureExtractionTimeMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - frameStartTime).count();
        const uint64_t localizationRngState = cv::theRNG().state;
        ORB_SLAM3::VisualLocalizationResult referencePrior;
        bool temporalTrackingAttemptedThisFrame = false;
        int temporalAssociationsThisFrame = 0;
        bool globalRetrievalRunThisFrame = false;
        bool globalRetrievalScheduledThisFrame = false;
        uint64_t postGlobalLocalizationRngState = localizationRngState;
        if (queryFeaturesReady) {
          if(temporalFirst) {
            const auto associations = temporalMapTracker.TrackFrame(
                gray, queryFeatures, temporalMetadata, featureMap, rgb.index, timestamp);
            temporalAssociationsThisFrame = static_cast<int>(associations.size());
            ORB_SLAM3::VisualLocalizationResult temporalPrior;
            if(!associations.empty()) {
                temporalTrackingAttemptedThisFrame = true;
                // This auxiliary solve cannot consume the global/SLAM RNG.
                cv::theRNG().state = localizationRngState;
                temporalPrior = localizer.LocalizeAssociations(
                    queryFeatures, associations, depthMeters);
                cv::theRNG().state = localizationRngState;
            }
            std::string temporalRejection;
            const bool temporalUsable = temporalPrior.accepted &&
                temporalPrior.globally_trusted_pose &&
                GlobalPriorPassesQualityGate(temporalPrior, &temporalRejection);
            const auto retrievalSnapshot = slam.GetTrackingFrameSnapshot();
            const bool newNativeKeyframe = retrievalSnapshot.valid &&
                retrievalSnapshot.last_keyframe_id != std::numeric_limits<uint64_t>::max() &&
                retrievalSnapshot.last_keyframe_id != lastGlobalRetrievalKeyframe;
            const int retrievalTrackingState = slam.GetTrackingState();
            globalRetrievalScheduledThisFrame = ORB_SLAM3::ScheduleGlobalRetrieval(
                rgb.index, lastGlobalRetrievalFrame, globalRetrievalInterval,
                newNativeKeyframe, retrievalTrackingState,
                lastGlobalRetrievalTrackingState, legacyRecoveryRetrievalEveryFrame);
            if(globalRetrievalScheduledThisFrame || !temporalUsable) {
                referencePrior = localizer.LocalizePrepared(queryFeatures, depthMeters,
                    !boundedTemporalRefresh || !temporalUsable);
                postGlobalLocalizationRngState = cv::theRNG().state;
                lastGlobalRetrievalFrame = rgb.index;
                lastGlobalRetrievalTrackingState = retrievalTrackingState;
                lastGlobalRetrievalKeyframe = retrievalSnapshot.last_keyframe_id;
                globalRetrievalRunThisFrame = true;
                temporalMetadata.appended_landmark_boundary_known =
                    referencePrior.appended_landmark_boundary_known;
                temporalMetadata.indexed_feature_count = referencePrior.indexed_feature_count;
                // A rejected optional refresh must not replace verified
                // current temporal identities with rejected correspondences.
                if(!boundedTemporalRefresh || !temporalUsable || referencePrior.accepted)
                    temporalMapTracker.SeedCurrent(queryFeatures, referencePrior,
                        featureMap, rgb.index, timestamp);
            }
            if(!referencePrior.accepted && temporalUsable)
                referencePrior = std::move(temporalPrior);
            referencePrior.temporal_tracking_attempted = temporalTrackingAttemptedThisFrame;
            referencePrior.temporal_associations = temporalAssociationsThisFrame;
          } else {
            referencePrior = localizer.LocalizePrepared(
                queryFeatures, depthMeters);
            postGlobalLocalizationRngState = cv::theRNG().state;
            globalRetrievalRunThisFrame = true;
            if(temporalMapTracking) {
                const auto associations = temporalMapTracker.Advance(
                    gray, queryFeatures, referencePrior, featureMap, rgb.index, timestamp);
                temporalAssociationsThisFrame = static_cast<int>(associations.size());
                if(!referencePrior.accepted && !associations.empty()) {
                    temporalTrackingAttemptedThisFrame = true;
                    cv::theRNG().state = localizationRngState;
                    auto temporalPrior = localizer.LocalizeAssociations(
                        queryFeatures, associations, depthMeters);
                    // The additional solve never changes the global/SLAM
                    // random stream or replaces an already accepted result.
                    cv::theRNG().state = postGlobalLocalizationRngState;
                    std::string rejection;
                    if(temporalPrior.accepted && temporalPrior.globally_trusted_pose &&
                       GlobalPriorPassesQualityGate(temporalPrior, &rejection))
                        referencePrior = std::move(temporalPrior);
                    referencePrior.temporal_tracking_attempted = true;
                    referencePrior.temporal_associations = temporalAssociationsThisFrame;
                }
            }
          }
            const bool tryProjection = !referencePrior.accepted &&
                options.projection_tracking && latestReferencePriorValid &&
                latestReferenceRecoveryGap <
                    options.projection_recovery_max_frames;
            if (tryProjection) {
                // Keep the established global RANSAC stream independent of
                // this recovery attempt on the next frame.
                cv::theRNG().state = localizationRngState;
                const float recoveryRadius = std::min(
                    options.projection_recovery_max_radius_px,
                    options.projection_search_radius_px *
                        std::pow(options.projection_recovery_radius_growth,
                                 static_cast<float>(
                                     latestReferenceRecoveryGap + 1)));
                Sophus::SE3f projectionSeed =
                    projectionRecoveryPoseValid
                        ? projectionRecoveryCameraFromMap
                        : latestReferenceCameraFromMap;
                ORB_SLAM3::VisualLocalizationResult trackedPrior =
                    localizer.LocalizeTracked(
                        queryFeatures, projectionSeed,
                        depthMeters, recoveryRadius);
                cv::theRNG().state = postGlobalLocalizationRngState;
                if (trackedPrior.accepted) {
                    referencePrior = std::move(trackedPrior);
                    // A projection match is useful for short-term visual
                    // tracking, but it is weaker than a fresh global
                    // retrieval.  Do not let a marginal projection result
                    // enter the SLAM global-pose-prior path: once accepted
                    // there, its absolute correction can overwrite the
                    // inertial/local state and poison the next fallback.
                    // Keep this promotion gate local to projection results;
                    // ordinary LocalizePrepared() results retain their
                    // existing acceptance policy.
                    std::string promotionRejection;
                    if (!ProjectionPriorPassesPromotionGate(
                            referencePrior, &promotionRejection)) {
                        referencePrior.accepted = false;
                        referencePrior.projection_tracking_used = false;
                        referencePrior.rejection_reason = promotionRejection;
                    }
                } else {
                    referencePrior.projection_tracking_attempted = true;
                    referencePrior.projected_landmarks =
                        trackedPrior.projected_landmarks;
                    referencePrior.projection_matches =
                        trackedPrior.projection_matches;
                    referencePrior.projection_pose_jump_rejected =
                        trackedPrior.projection_pose_jump_rejected;
                    referencePrior.projection_translation_correction_m =
                        trackedPrior.projection_translation_correction_m;
                    referencePrior.projection_rotation_correction_deg =
                        trackedPrior.projection_rotation_correction_deg;
                    if (trackedPrior.projection_pose_jump_rejected) {
                        referencePrior.rejection_reason =
                            trackedPrior.rejection_reason;
                    }
                }
            }
        } else {
            temporalMapTracker.Reset();
            referencePrior = MakeQueryExtractionFailureResult(
                queryFeatures, queryFeatureError);
        }
        globalRetrievalRunCount += globalRetrievalRunThisFrame ? 1 : 0;
        globalRetrievalSkippedCount += queryFeaturesReady && !globalRetrievalRunThisFrame ? 1 : 0;
        projectionTrackingAttemptedCount +=
            referencePrior.projection_tracking_attempted ? 1 : 0;
        projectionTrackingUsedCount +=
            referencePrior.projection_tracking_used ? 1 : 0;
        temporalTrackingAttemptedCount += temporalTrackingAttemptedThisFrame ? 1 : 0;
        temporalTrackingUsedCount += referencePrior.temporal_tracking_used ? 1 : 0;
        const uint64_t postReferenceLocalizationRngState = cv::theRNG().state;
        const double referenceLocalizationTimeMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - frameStartTime).count();
        ORB_SLAM3::VisualLocalizationResult fallbackPrior;
        bool fallbackAttempted = false;
        double fallbackLocalizationTimeMs = 0.0;
        if (queryFeaturesReady && options.reference_first_localization &&
            !referencePrior.accepted) {
            fallbackAttempted = true;
            ++localizationFallbackArm.attempted_frames;
            cv::theRNG().state = localizationRngState;
            const auto fallbackStartTime = std::chrono::steady_clock::now();
            fallbackPrior = localizationFallbackArm.localizer->LocalizePrepared(
                queryFeatures, depthMeters);
            fallbackLocalizationTimeMs =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - fallbackStartTime)
                    .count();
            localizationFallbackArm.solved_frames +=
                fallbackPrior.solved ? 1 : 0;
            localizationFallbackArm.accepted_frames +=
                fallbackPrior.accepted ? 1 : 0;
        }
        const ORB_SLAM3::VisualLocalizationSelection priorSelection =
            ORB_SLAM3::SelectReferenceFirstLocalization(
                referencePrior,
                fallbackAttempted ? &fallbackPrior : nullptr);
        const ORB_SLAM3::VisualLocalizationResult& prior =
            priorSelection.result
                ? *priorSelection.result
                : (fallbackAttempted ? fallbackPrior : referencePrior);
        const std::string priorMapLabel =
            priorSelection.source ==
                    ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE
                ? "reference"
                : (priorSelection.source ==
                           ORB_SLAM3::VisualLocalizationSelectionSource::FALLBACK
                       ? localizationFallbackArm.spec.label
                       : "none");
        const std::string priorDiagnosticMapLabel =
            priorSelection.source ==
                    ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE
                ? "reference"
                : (fallbackAttempted
                       ? localizationFallbackArm.spec.label
                       : "reference");
        // Keep the raw VisualLocalizer result intact for diagnostics, but do
        // not allow a weak absolute solution to overwrite the live SLAM
        // state.  This gate is deliberately after map selection so it also
        // protects an explicitly selected fallback map.
        bool globalPriorQualityRejected = false;
        std::string globalPriorQualityRejection;
        if (prior.accepted &&
            !GlobalPriorPassesQualityGate(
                prior, &globalPriorQualityRejection)) {
            globalPriorQualityRejected = true;
        }
        // Only compare against a one-frame prediction when the previous
        // frame itself supplied a trusted map anchor.  After any matching
        // gap, reset, or recovery, the next accepted PnP result is a
        // relocalization candidate and must be allowed through.
        const bool temporalPredictionAvailable =
            latestReferencePriorValid && projectionRecoveryPoseValid &&
            latestReferenceRecoveryGap == 0 && previousSlamPoseValid &&
            previousSlamFrameIndex + 1 == rgb.index &&
            projectionRecoveryCameraFromMap.matrix().allFinite() &&
            // Raw local motion is comparable with a map-frame pose only
            // after the active Atlas itself has been transformed into the
            // persistent frame.  A merely stable bridge still requires a
            // similarity conversion (including scale), which this check
            // intentionally does not perform.
            atlasReferenceInstalled;
        bool globalPriorTemporalRejected = false;
        std::string globalPriorTemporalRejection;
        if (!independentCoordinateMode && prior.accepted &&
            !globalPriorQualityRejected &&
            !GlobalPriorPassesTemporalGate(
                prior, temporalPredictionAvailable,
                temporalPredictionAvailable,
                projectionRecoveryCameraFromMap,
                &globalPriorTemporalRejection)) {
            globalPriorTemporalRejected = true;
            ++globalPosePriorTemporalRejected;
        }
        const std::string priorApplicationRejectionReason =
            globalPriorQualityRejected
                ? globalPriorQualityRejection
                : (globalPriorTemporalRejected
                       ? globalPriorTemporalRejection
                       : prior.rejection_reason);
        const double priorLocalizationTimeMs =
            referenceLocalizationTimeMs + fallbackLocalizationTimeMs;
        std::vector<ORB_SLAM3::VisualLocalizationResult,
                    Eigen::aligned_allocator<ORB_SLAM3::VisualLocalizationResult>>
            localizationAbResults;
        std::vector<double> localizationAbTimesMs;
        localizationAbResults.reserve(localizationAbArms.size());
        localizationAbTimesMs.reserve(localizationAbArms.size());
        for (LocalizationAbArm& arm : localizationAbArms) {
            cv::theRNG().state = localizationRngState;
            const auto armStartTime = std::chrono::steady_clock::now();
            localizationAbResults.push_back(
                queryFeaturesReady
                    ? arm.localizer->LocalizePrepared(queryFeatures,
                                                      depthMeters)
                    : MakeQueryExtractionFailureResult(queryFeatures,
                                                       queryFeatureError));
            localizationAbTimesMs.push_back(
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - armStartTime).count());
            arm.solved_frames += localizationAbResults.back().solved ? 1 : 0;
            arm.accepted_frames +=
                localizationAbResults.back().accepted ? 1 : 0;
        }
        // The active fallback and passive A/B maps start from the same frame
        // RNG state as the reference. Restore the reference post-state before
        // SLAM so enabling either experiment cannot perturb its random stream.
        cv::theRNG().state = postReferenceLocalizationRngState;
        bool selectedMapHasKeyframeIndex = keyframeIndexLoaded;
        std::size_t selectedMapSize = featureMap.Size();
        if (fallbackAttempted &&
            priorSelection.source !=
                ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE) {
            selectedMapHasKeyframeIndex = true;
            selectedMapSize = localizationFallbackArm.feature_map->Size();
        }
        const bool retrievalRequested = queryFeaturesReady &&
            localizerConfig.retrieval.enabled &&
            (selectedMapHasKeyframeIndex ||
             selectedMapSize > static_cast<std::size_t>(
                 localizerConfig.retrieval.maximum_candidates));
        if (retrievalRequested) ++retrievalRequestedCount;
        if (prior.retrieval_candidates > 0) ++retrievalCandidateCount;
        if (prior.retrieval_fallback_exhaustive) ++retrievalFallbackCount;
        if (prior.keyframe_retrieval_attempted) {
            ++keyframeRetrievalAttemptedCount;
            if (prior.keyframe_retrieval_candidates > 0) {
                ++keyframeRetrievalCandidateCount;
            }
            if (prior.keyframe_retrieval_fallback_landmark) {
                ++keyframeRetrievalFallbackCount;
            }
        }

        // Keep lifecycle evidence immutable until the fallback tracker has
        // finished this frame. A coordinate reset discovered below must make
        // the whole frame read-only with respect to the persistent map.
        ORB_SLAM3::VisualFeatureLifecycleReport lifecycleFrame;
        ORB_SLAM3::VisualFeatureLifecycleReport lifecycleViewpointAbFrame;

        std::vector<ORB_SLAM3::IMU::Point> imuMeasurements;
        if (useImu) imuMeasurements = imuInput.ConsumeThrough(timestamp);

        // Supply independent prior-map observations to Tracker's own VI
        // window. Fixed-map pixels join raw IMU/local pixels through one
        // shared metric SE(3) relation. PnP is initialization only. The fallback is
        // an explicit ablation; the same map observation enters only one arm.
        if (priorMapObservationsEnabled && prior.accepted &&
            !globalPriorQualityRejected && !globalPriorTemporalRejected &&
            prior.T_camera_map.matrix().allFinite()) {
            ORB_SLAM3::MapVioBackend::MapAnchor observation;
            observation.source_id = priorMapLabel;
            observation.camera_from_map = prior.T_camera_map.cast<double>();
            observation.observations = prior.map_observations;
            observation.inliers = prior.inliers;
            observation.reprojection_rmse_px = prior.reprojection_rmse;
            if (prior.pose_information_valid && prior.pose_covariance.allFinite()) {
                observation.covariance = 0.5 *
                    (prior.pose_covariance + prior.pose_covariance.transpose());
            } else {
                observation.covariance.setZero();
                observation.covariance.topLeftCorner<3, 3>().diagonal().setConstant(
                    0.0003046174197867086); // one degree squared
                observation.covariance.bottomRightCorner<3, 3>().diagonal().setConstant(
                    0.0025); // 5 cm squared
            }
            if (slam.QueueMapRelativeObservation(observation,
                                                  previousVisualRecoveryEpoch)) {
                ++onlineMapObservationsQueued;
            } else {
                ++onlineMapObservationsRejected;
            }
        }

        // Feed only a local relative factor into Tracker. The first reliable
        // map match becomes an anchor; each later reliable match is paired
        // with that anchor and corrected online in the SLAM coordinate
        // system. No map-to-local transform or absolute map pose is queued.
        bool relativeConstraintQueuedThisFrame = false;
        bool relativeConstraintBaselineReadyThisFrame = false;
        if (!priorMapObservationsEnabled && prior.accepted && !globalPriorQualityRejected &&
            !globalPriorTemporalRejected &&
            prior.T_camera_map.matrix().allFinite() && relativeAnchorValid &&
            priorMapLabel == relativeAnchorMapLabel &&
            (independentCoordinateMode ||
             relativeAnchorRecoveryEpoch == previousVisualRecoveryEpoch) &&
            relativeAnchorMapId == currentLocalMapId &&
            relativeAnchorCoordinateRevision ==
                currentLocalCoordinateRevision &&
            relativeAnchorCameraFromMap.matrix().allFinite() &&
            relativeAnchorCameraFromLocal.matrix().allFinite()) {
            const Sophus::SE3f previousFromCurrent =
                relativeAnchorCameraFromMap * prior.T_camera_map.inverse();
            const float translationBaseline =
                previousFromCurrent.translation().norm();
            const float rotationBaseline =
                previousFromCurrent.so3().log().norm();
            const std::size_t frameGap =
                (rgb.index >= relativeAnchorFrameId)
                    ? static_cast<std::size_t>(
                          rgb.index - relativeAnchorFrameId)
                    : 0;
            // Keep one reliable match as the local anchor until the next
            // match has a meaningful temporal or geometric baseline.  This
            // avoids feeding a stream of weak adjacent-frame factors into
            // Tracker, while still allowing a sparse sequence of matches to
            // form a long-baseline factor when it finally reappears.
            relativeConstraintBaselineReadyThisFrame =
                frameGap >= relativeAnchorMinimumFrameGap ||
                (std::isfinite(translationBaseline) &&
                 translationBaseline >= relativeAnchorMinimumTranslationM) ||
                (std::isfinite(rotationBaseline) &&
                 rotationBaseline >= relativeAnchorMinimumRotationRad);
            if (!relativeConstraintBaselineReadyThisFrame) {
                ++relativeAnchorBaselineSuppressed;
            } else if (translationBaseline < 1e-4f &&
                       rotationBaseline < 1e-4f) {
            } else {
                Eigen::Matrix<double, 6, 6> information;
                if (!BuildRelativeConstraintInformation(
                        relativeAnchorCovariance,
                        relativeAnchorInformation, prior, &information)) {
                } else {
                    ORB_SLAM3::RelativeMapConstraint constraint;
                    constraint.previous_frame_id = relativeAnchorFrameId;
                    constraint.current_frame_id = rgb.index;
                    constraint.previous_camera_from_local =
                        relativeAnchorCameraFromLocal;
                    constraint.previous_camera_from_current_camera =
                        previousFromCurrent;
                    constraint.information = information;
                    constraint.previous_inliers = std::max(0, relativeAnchorInliers);
                    constraint.current_inliers = std::max(0, prior.inliers);
                    constraint.inliers = std::min(
                        constraint.previous_inliers,
                        constraint.current_inliers);
                    constraint.previous_reprojection_rmse_px =
                        relativeAnchorReprojectionRmse;
                    constraint.current_reprojection_rmse_px =
                        std::max(0.0, static_cast<double>(prior.reprojection_rmse));
                    constraint.reprojection_rmse_px =
                        std::isfinite(relativeAnchorReprojectionRmse) &&
                                std::isfinite(prior.reprojection_rmse)
                            ? 0.5 * (relativeAnchorReprojectionRmse +
                                     static_cast<double>(prior.reprojection_rmse))
                            : static_cast<double>(prior.reprojection_rmse);
                    constraint.local_map_id =
                        static_cast<uint64_t>(relativeAnchorMapId);
                    constraint.local_coordinate_revision =
                        relativeAnchorCoordinateRevision;
                    constraint.source_generation =
                        independentCoordinateMode
                            ? previousVisualRecoveryEpoch
                            : relativeAnchorRecoveryEpoch;
                    if (slam.QueueRelativeMapConstraint(constraint)) {
                        ++relativeConstraintQueued;
                        relativeConstraintQueuedThisFrame = true;
                    } else {
                        ++relativeConstraintRejected;
                    }
                }
            }
        }
        // The absolute prior path is deliberately disabled. Keep the legacy
        // acknowledgement variable false so downstream reports cannot treat
        // a relative correction as a persistent-map pose handoff.
        const bool globalPosePriorQueuedThisFrame = false;

        // The fallback tracker sees the same raw frame as the regular SLAM
        // executable and remains alive across the prior-map outage.
        Sophus::SE3f slamCameraFromLocal;
        const auto slamTrackingStartTime = std::chrono::steady_clock::now();
        if (options.depth.empty()) {
            slamCameraFromLocal = slam.TrackMonocular(
                rgb.image, timestamp, imuMeasurements, rgb.name,
                queryFeaturesReady ? &preparedFeatures : nullptr);
        } else {
            slamCameraFromLocal = slam.TrackRGBD(
                rgb.image, depth.image, timestamp, imuMeasurements, rgb.name);
        }
        const double slamTrackingTimeMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - slamTrackingStartTime).count();
        bool backendSynchronized = true;
        bool backendLocalMappingIdle = true;
        bool backendLoopClosingIdle = true;
        int backendRemainingKeyframes = 0;
        int backendRemainingLoopKeyframes = 0;
        double backendWaitMs = 0.0;
        if (options.deterministic_step) {
            const auto backendWaitStart = std::chrono::steady_clock::now();
            backendSynchronized = slam.SynchronizeDeterministicStep(
                options.deterministic_step_timeout_ms,
                &backendLocalMappingIdle, &backendLoopClosingIdle,
                &backendRemainingKeyframes,
                &backendRemainingLoopKeyframes);
            backendWaitMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - backendWaitStart).count();
            backendWaitTotalMs += backendWaitMs;
            backendMaximumRemainingKeyframes = std::max(
                backendMaximumRemainingKeyframes, backendRemainingKeyframes);
            backendMaximumRemainingLoopKeyframes = std::max(
                backendMaximumRemainingLoopKeyframes,
                backendRemainingLoopKeyframes);
            if (backendSynchronized) {
                ++backendSynchronizedFrames;
            } else {
                ++backendUnsynchronizedFrames;
                std::cerr << "[visual-localization] deterministic-step "
                             "backend barrier timed out at frame "
                          << rgb.index << " local_mapping_idle="
                          << (backendLocalMappingIdle ? 1 : 0)
                          << " loop_closing_idle="
                          << (backendLoopClosingIdle ? 1 : 0)
                          << " remaining_keyframes="
                          << backendRemainingKeyframes
                          << " remaining_loop_keyframes="
                          << backendRemainingLoopKeyframes << std::endl;
                deterministicBarrierFailed = true;
            }
        }
        const ORB_SLAM3::TrackingFrameSnapshot slamSnapshot =
            slam.GetTrackingFrameSnapshot();
        if (onlineMapVioEnabled) {
            ORB_SLAM3::MapVioBackend::Result currentWindow;
            if (slam.GetOnlineMapVioSnapshot(&currentWindow, false) &&
                currentWindow.local_valid && currentWindow.tracker_state_applied &&
                std::abs(currentWindow.state.timestamp - timestamp) < 1e-5) {
                ++onlineMapVioFrames;
                onlineSegmentGenerations[currentWindow.history_segment_id] =
                    std::make_pair(static_cast<uint64_t>(slamSnapshot.map_id),
                                   slamSnapshot.coordinate_revision);
            }
            ORB_SLAM3::MapVioBackend::Result completedWindow;
            while (slam.PopCompletedOnlineMapVioSnapshot(&completedWindow)) {
                const auto generation = onlineSegmentGenerations.find(
                    completedWindow.history_segment_id);
                if (generation != onlineSegmentGenerations.end()) {
                    OnlineLocalVioSegment segment;
                    segment.map_id = generation->second.first;
                    segment.coordinate_revision = generation->second.second;
                    segment.result = std::move(completedWindow);
                    onlineLocalVioSegments.push_back(std::move(segment));
                }
            }
        }
        if (independentCoordinateMode &&
            !options.slam_trajectory_output.empty()) {
            LocalSlamTrajectoryRow trajectoryRow;
            trajectoryRow.frame_index = rgb.index;
            trajectoryRow.timestamp = timestamp;
            trajectoryRow.tracking_state = slamSnapshot.valid
                ? slamSnapshot.tracking_state : 0;
            trajectoryRow.map_id = slamSnapshot.valid
                ? static_cast<uint64_t>(slamSnapshot.map_id)
                : std::numeric_limits<uint64_t>::max();
            trajectoryRow.coordinate_revision = slamSnapshot.valid
                ? slamSnapshot.coordinate_revision : 0;
            trajectoryRow.visual_recovery_epoch = slamSnapshot.valid
                ? slamSnapshot.visual_recovery_epoch : 0;
            trajectoryRow.pose_valid = slamSnapshot.valid &&
                slamSnapshot.pose_valid &&
                slamSnapshot.camera_from_local.matrix().allFinite();
            trajectoryRow.pose_is_unverified_hold = slamSnapshot.valid &&
                slamSnapshot.pose_is_unverified_hold &&
                trajectoryRow.pose_valid;
            if (trajectoryRow.pose_valid) {
                trajectoryRow.camera_from_local =
                    slamSnapshot.camera_from_local;
            }
            localSlamTrajectoryRows.push_back(std::move(trajectoryRow));
        }
        const bool relativeConstraintAckMatchesFrame =
            slamSnapshot.valid &&
            (slamSnapshot.relative_map_constraint_current_frame_id < 0 ||
             slamSnapshot.relative_map_constraint_current_frame_id == rgb.index);
        const bool relativeConstraintConsumedThisFrame =
            relativeConstraintAckMatchesFrame &&
            slamSnapshot.relative_map_constraint_consumed;
        const bool relativeConstraintAcceptedThisFrame =
            relativeConstraintAckMatchesFrame &&
            slamSnapshot.relative_map_constraint_accepted;
        const bool relativeConstraintOptimizedThisFrame =
            relativeConstraintAckMatchesFrame &&
            slamSnapshot.relative_map_constraint_optimized;
        const bool relativeConstraintAppliedThisFrame =
            relativeConstraintAckMatchesFrame &&
            slamSnapshot.relative_map_constraint_applied;
        const bool relativeConstraintRecoveryAttemptedThisFrame =
            relativeConstraintAckMatchesFrame &&
            slamSnapshot.relative_map_constraint_recovery_attempted;
        const bool relativeConstraintRecoveryAppliedThisFrame =
            relativeConstraintAckMatchesFrame &&
            slamSnapshot.relative_map_constraint_recovery_applied;
        if (relativeConstraintConsumedThisFrame) ++relativeConstraintConsumed;
        if (relativeConstraintAcceptedThisFrame) ++relativeConstraintAccepted;
        if (relativeConstraintOptimizedThisFrame) ++relativeConstraintOptimized;
        if (relativeConstraintAppliedThisFrame) ++relativeConstraintApplied;
        if (relativeConstraintRecoveryAttemptedThisFrame) {
            ++relativeConstraintRecoveryAttempted;
        }
        if (relativeConstraintRecoveryAppliedThisFrame) {
            ++relativeConstraintRecoveryApplied;
        }
        const bool globalPosePriorAckMatchesFrame =
            slamSnapshot.valid &&
            slamSnapshot.global_pose_prior_frame_id ==
                static_cast<long long>(rgb.index);
        const bool globalPosePriorConsumedThisFrame =
            globalPosePriorAckMatchesFrame &&
            slamSnapshot.global_pose_prior_consumed;
        const bool globalPosePriorAcceptedThisFrame =
            globalPosePriorAckMatchesFrame &&
            slamSnapshot.global_pose_prior_accepted;
        const bool globalPosePriorOptimizedThisFrame =
            globalPosePriorAckMatchesFrame &&
            slamSnapshot.global_pose_prior_optimized;
        const bool globalPosePriorAppliedThisFrame =
            globalPosePriorAckMatchesFrame &&
            slamSnapshot.global_pose_prior_applied;
        const bool globalPosePriorDeltaTestedThisFrame =
            globalPosePriorAckMatchesFrame &&
            slamSnapshot.global_pose_prior_delta_tested;
        const bool globalPosePriorDeltaWithinLimitThisFrame =
            globalPosePriorAckMatchesFrame &&
            slamSnapshot.global_pose_prior_delta_within_limit;
        const double globalPosePriorTranslationDeltaM =
            globalPosePriorAckMatchesFrame
                ? slamSnapshot.global_pose_prior_translation_delta_m
                : std::numeric_limits<double>::quiet_NaN();
        const double globalPosePriorRotationDeltaDeg =
            globalPosePriorAckMatchesFrame
                ? slamSnapshot.global_pose_prior_rotation_delta_rad *
                      57.29577951308232
                : std::numeric_limits<double>::quiet_NaN();
        // A failed ordinary-tracking consistency check means the optimizer
        // deliberately ignored this PnP measurement. Do not then select that
        // same pose independently unless the explicit map-point recovery
        // path managed to apply and verify it.
        const bool priorRejectedBySlamConsistency =
            prior.accepted &&
            options.pnp_slam_max_translation_delta_m > 0.0f &&
            globalPosePriorDeltaTestedThisFrame &&
            !globalPosePriorDeltaWithinLimitThisFrame &&
            !globalPosePriorAppliedThisFrame;
        const bool priorUsable = prior.accepted &&
            !globalPriorQualityRejected &&
            !globalPriorTemporalRejected &&
            !priorRejectedBySlamConsistency;
        // Do not advance the projection-recovery state before Tracking has
        // acknowledged this frame's absolute prior.  A PnP result can be
        // rejected by the SLAM consistency check after it was computed; using
        // that rejected pose as the next prediction seed creates a jump in
        // the recovery search window.
        const bool currentPriorCanAnchorPrediction =
            referencePrior.accepted && priorUsable &&
            (!globalPosePriorQueuedThisFrame ||
             globalPosePriorAppliedThisFrame);
        if (currentPriorCanAnchorPrediction &&
            prior.T_camera_map.matrix().allFinite()) {
            latestReferenceCameraFromMap = prior.T_camera_map;
            projectionRecoveryCameraFromMap = prior.T_camera_map;
            projectionRecoveryPoseValid = true;
            latestReferencePriorValid = true;
            latestReferenceRecoveryGap = 0;
        } else if (!currentPriorCanAnchorPrediction &&
                   latestReferencePriorValid) {
            ++latestReferenceRecoveryGap;
            if (latestReferenceRecoveryGap >=
                options.projection_recovery_max_frames) {
                latestReferencePriorValid = false;
                projectionRecoveryPoseValid = false;
            }
        }
        if (globalPosePriorConsumedThisFrame) ++globalPosePriorConsumed;
        if (globalPosePriorAcceptedThisFrame) {
            ++globalPosePriorAcceptedByTracking;
        }
        if (globalPosePriorOptimizedThisFrame) ++globalPosePriorOptimized;
        if (globalPosePriorAppliedThisFrame) ++globalPosePriorApplied;
        if (priorRejectedBySlamConsistency) ++pnpSlamConsistencyRejected;
        if (slamSnapshot.pose_valid) {
            slamCameraFromLocal = slamSnapshot.camera_from_local;
        }
        const int slamState = slamSnapshot.valid
            ? slamSnapshot.tracking_state : 0;
        const uint64_t visualRecoveryEpoch = slamSnapshot.valid
            ? slamSnapshot.visual_recovery_epoch : 0;
        ORB_SLAM3::SlamCoordinateResetState coordinateReset;
        bool slamRecoveryEvent = false;
        if (!visualRecoveryEpochInitialized) {
            previousVisualRecoveryEpoch = visualRecoveryEpoch;
            visualRecoveryEpochInitialized = true;
        } else if (visualRecoveryEpoch != previousVisualRecoveryEpoch) {
            slamRecoveryEvent = true;
            previousVisualRecoveryEpoch = visualRecoveryEpoch;
        }
        const bool slamValid = slamSnapshot.valid && slamSnapshot.pose_valid &&
                               (slamState == 2 || slamState == 5) &&
                               slamCameraFromLocal.matrix().allFinite();
        ORB_SLAM3::Map* currentLocalMap = slamSnapshot.valid
            ? slamSnapshot.map : nullptr;
        const unsigned long localMapId = currentLocalMap
            ? slamSnapshot.map_id
            : std::numeric_limits<unsigned long>::max();
        const uint64_t localCoordinateRevision = currentLocalMap
            ? slamSnapshot.coordinate_revision
            : 0;
        // Installing an accepted absolute prior in the already aligned Atlas
        // can legitimately move the numeric tracker pose by more than one
        // physical frame step.  Keep reporting that step, but do not classify
        // this known absolute correction as an autonomous SLAM jump.
        const bool appliedAbsolutePriorInInstalledAtlas =
            globalPosePriorAppliedThisFrame && atlasReferenceInstalled &&
            currentLocalMap && currentLocalMap == atlasReferenceMap &&
            localMapId == atlasReferenceMapId;
        const bool appliedRelativeConstraintInIndependentCoordinates =
            ORB_SLAM3::SlamRelativeMapConstraintExplainsPoseJump(
                independentCoordinateMode,
                relativeConstraintAcceptedThisFrame,
                relativeConstraintAppliedThisFrame);
        // A RECENTLY_LOST frame still carries a valid motion-model/IMU pose.
        // It is not allowed to support a permanent map update, but it is a
        // valid short-term relative-motion sample for the trajectory after a
        // prior-map anchor.  The old `slamValid` predicate excluded this
        // state, so one failed visual frame immediately produced
        // pose_source=none even though the tracker had a usable prediction.
        const bool slamPropagationPoseUsable =
            slamSnapshot.valid && slamSnapshot.pose_valid &&
            (slamState == 2 || slamState == 3 || slamState == 5) &&
            !slamSnapshot.pose_is_unverified_hold &&
            currentLocalMap && slamCameraFromLocal.matrix().allFinite();
        float slamTranslationStepM =
            std::numeric_limits<float>::quiet_NaN();
        float slamRotationStepDeg =
            std::numeric_limits<float>::quiet_NaN();
        bool slamPoseJumpDetected = false;
        bool slamPoseJumpBoundary = false;
        const bool comparableSlamPose =
            slamPropagationPoseUsable && previousSlamPoseValid &&
            rgb.index == previousSlamFrameIndex + 1 &&
            std::isfinite(timestamp) && std::isfinite(previousSlamTimestamp) &&
            timestamp > previousSlamTimestamp &&
            currentLocalMap && currentLocalMap == previousSlamMap &&
            localMapId == previousSlamMapId &&
            localCoordinateRevision == previousSlamCoordinateRevision;
        if (comparableSlamPose) {
            const Eigen::Vector3f currentCenter =
                slamCameraFromLocal.inverse().translation();
            const Eigen::Vector3f previousCenter =
                previousSlamCameraFromLocal.inverse().translation();
            if (currentCenter.allFinite() && previousCenter.allFinite()) {
                slamTranslationStepM =
                    (currentCenter - previousCenter).norm();
            }
            slamRotationStepDeg = RotationStepDegrees(
                previousSlamCameraFromLocal, slamCameraFromLocal);
            slamPoseJumpDetected =
                !appliedAbsolutePriorInInstalledAtlas &&
                !appliedRelativeConstraintInIndependentCoordinates &&
                ((std::isfinite(slamTranslationStepM) &&
                  slamTranslationStepM >
                      options.slam_max_frame_translation_jump_m) ||
                 (std::isfinite(slamRotationStepDeg) &&
                  slamRotationStepDeg >
                 options.slam_max_frame_rotation_jump_deg));
            slamPoseJumpBoundary = slamPoseJumpDetected &&
                !previousSlamPoseJumpDetected;
            if (!slamPoseJumpDetected &&
                !appliedAbsolutePriorInInstalledAtlas &&
                !appliedRelativeConstraintInIndependentCoordinates) {
                const Sophus::SE3f rawRelativeCameraMotion =
                    slamCameraFromLocal *
                    previousSlamCameraFromLocal.inverse();
                projectionRelativeMapMotion = Sophus::SE3f(
                    rawRelativeCameraMotion.unit_quaternion(),
                    rawRelativeCameraMotion.translation());
                projectionMotionValid =
                    projectionRelativeMapMotion.matrix().allFinite();
            } else {
                // An applied map constraint is a pose correction, not a
                // physical inter-frame motion. Start the next relative chain
                // from the corrected pose without replaying this step in the
                // projection prediction.
                projectionMotionValid = false;
            }
        } else {
            projectionMotionValid = false;
        }
        // Advance the recovery seed with the motion just estimated by SLAM.
        // This runs after Tracking, so the next frame's projection search is
        // centred at the predicted map pose instead of the last successful
        // global match.  A reset or jump never propagates this prediction.
        // A fresh map prior is already the current-frame pose.  The relative
        // motion computed above is also from the previous input frame to this
        // frame, so applying it after a fresh anchor would advance the seed by
        // one frame and create alternating temporal-gate rejections.  Apply
        // the increment only while propagating an older seed.
        if (currentPriorCanAnchorPrediction &&
            referencePrior.T_camera_map.matrix().allFinite()) {
            projectionRecoveryCameraFromMap = referencePrior.T_camera_map;
            projectionRecoveryPoseValid = true;
            projectionMotionValid = false;
        } else if (latestReferencePriorValid &&
                   projectionRecoveryPoseValid && projectionMotionValid &&
                   !slamPoseJumpDetected && !slamRecoveryEvent) {
            Sophus::SE3f predictionBase = projectionRecoveryCameraFromMap;
            float predictionScale = 1.0f;
            if (bridge.ScaleValidated() &&
                std::isfinite(bridge.MapFromLocalScale()) &&
                bridge.MapFromLocalScale() > 0.0f) {
                predictionScale = bridge.MapFromLocalScale();
            }
            const Eigen::Vector3f scaledTranslation =
                predictionScale * projectionRelativeMapMotion.translation();
            const Sophus::SE3f scaledRelativeMotion(
                projectionRelativeMapMotion.unit_quaternion(),
                scaledTranslation);
            projectionRecoveryCameraFromMap =
                scaledRelativeMotion * predictionBase;
            projectionRecoveryPoseValid =
                projectionRecoveryCameraFromMap.matrix().allFinite();
        } else if (slamPoseJumpDetected) {
            projectionRecoveryPoseValid = false;
            projectionMotionValid = false;
        }
        if (slamPropagationPoseUsable && currentLocalMap) {
            previousSlamCameraFromLocal = slamCameraFromLocal;
            previousSlamPoseValid = true;
            previousSlamFrameIndex = rgb.index;
            previousSlamTimestamp = timestamp;
            previousSlamMap = currentLocalMap;
            previousSlamMapId = localMapId;
            previousSlamCoordinateRevision = localCoordinateRevision;
        } else {
            previousSlamPoseValid = false;
            previousSlamFrameIndex = -1;
            previousSlamTimestamp = -1.0;
            previousSlamMap = nullptr;
            previousSlamMapId =
                std::numeric_limits<unsigned long>::max();
            previousSlamCoordinateRevision = 0;
        }
        if (slamRecoveryEvent && !independentCoordinateMode) {
            coordinateReset.Observe(
                ORB_SLAM3::SlamCoordinateResetCause::VISUAL_RECOVERY);
            ++slamRecoveryBridgeResets;
        }
        if (slamPoseJumpBoundary) {
            coordinateReset.Observe(
                ORB_SLAM3::SlamCoordinateResetCause::POSE_JUMP);
            ++slamPoseJumpBridgeResets;
        }
        if (currentLocalMap && !currentLocalMapPointer) {
            currentLocalMapPointer = currentLocalMap;
            currentLocalMapId = localMapId;
            currentLocalCoordinateRevision = localCoordinateRevision;
            localCoordinateRevisionInitialized = true;
        } else if (currentLocalMap &&
                   (currentLocalMap != currentLocalMapPointer ||
                    localMapId != currentLocalMapId)) {
            currentLocalMapPointer = currentLocalMap;
            currentLocalMapId = localMapId;
            currentLocalMapInitKfId =
                std::numeric_limits<unsigned long>::max();
            currentLocalCoordinateRevision = localCoordinateRevision;
            localCoordinateRevisionInitialized = true;
            coordinateReset.Observe(
                ORB_SLAM3::SlamCoordinateResetCause::MAP_CHANGED);
        }
        if (currentLocalMap) {
            const uint64_t coordinateRevision = localCoordinateRevision;
            if (!localCoordinateRevisionInitialized) {
                currentLocalCoordinateRevision = coordinateRevision;
                localCoordinateRevisionInitialized = true;
            } else if (coordinateRevision != currentLocalCoordinateRevision) {
                currentLocalCoordinateRevision = coordinateRevision;
                coordinateReset.Observe(
                    ORB_SLAM3::SlamCoordinateResetCause::
                        COORDINATE_REVISION_CHANGED);
            }
        } else {
            currentLocalMapPointer = nullptr;
            currentLocalMapId = std::numeric_limits<unsigned long>::max();
            localCoordinateRevisionInitialized = false;
            currentLocalCoordinateRevision = 0;
        }
        if (currentLocalMap && slamSnapshot.map_has_keyframes) {
            const unsigned long initKfId =
                slamSnapshot.initial_keyframe_id;
            if (currentLocalMapInitKfId ==
                std::numeric_limits<unsigned long>::max()) {
                currentLocalMapInitKfId = initKfId;
            } else if (initKfId != currentLocalMapInitKfId) {
                currentLocalMapInitKfId = initKfId;
                coordinateReset.Observe(
                    ORB_SLAM3::SlamCoordinateResetCause::
                        INITIAL_KEYFRAME_CHANGED);
            }
        }
        const bool slamImuInitialized =
            useImu && currentLocalMap && slamSnapshot.imu_initialized;
        const bool slamImuBa1 =
            useImu && currentLocalMap && slamSnapshot.imu_ba1;
        const bool slamImuBa2 =
            useImu && currentLocalMap && slamSnapshot.imu_ba2;
        const bool snapshotVisualMetricWorldInstalled =
            fixedScaleImuBootstrap && slamSnapshot.valid &&
            currentLocalMap && slamSnapshot.external_world_installed;
        if (fixedScaleImuBootstrap) {
            const bool sameVisualMetricWorld =
                visualMetricWorldInstalled &&
                currentLocalMap == atlasReferenceMap &&
                localMapId == atlasReferenceMapId;
            if (snapshotVisualMetricWorldInstalled && !sameVisualMetricWorld) {
                // This also handles a first-frame map created directly from
                // prior observations. Its world is visual metric; its IMU
                // flags still report the real fixed-scale solve state.
                visualMetricWorldInstalled = true;
                atlasReferenceMap = currentLocalMap;
                atlasReferenceMapId = localMapId;
                bridge.AdoptInstalledCoordinateFrame();
                ++visualMetricWorldInstallations;
                std::cout << "[visual-localization] adopted visual metric world: frame="
                          << rgb.index << " map_id=" << localMapId
                          << " revision=" << localCoordinateRevision
                          << " recovery_epoch=" << visualRecoveryEpoch
                          << " imu_initialized=" << (slamImuInitialized ? 1 : 0)
                          << std::endl;
            }
            const bool fixedScaleImuReady =
                snapshotVisualMetricWorldInstalled && slamImuInitialized;
            if (fixedScaleImuReady &&
                (!atlasReferenceInstalled || !sameVisualMetricWorld)) {
                ++fixedScaleImuReadyTransitions;
                fixedScaleImuReadyMapRevisions[localMapId] =
                    localCoordinateRevision;
                std::cout << "[visual-localization] fixed-scale IMU ready: frame="
                          << rgb.index << " map_id=" << localMapId
                          << " revision=" << localCoordinateRevision
                          << " recovery_epoch=" << visualRecoveryEpoch
                          << " gravity_map=" << slamSnapshot.gravity_world.transpose()
                          << " ba1=" << (slamImuBa1 ? 1 : 0)
                          << " ba2=" << (slamImuBa2 ? 1 : 0) << std::endl;
            }
            visualMetricWorldInstalled = snapshotVisualMetricWorldInstalled;
            atlasReferenceInstalled = fixedScaleImuReady;
            if (visualMetricWorldInstalled && !fixedScaleImuReady)
                ++visualMetricWorldPendingImuFrames;
        }
        // The fixed-scale initializer audits the already installed visual
        // metric world without changing its pose or scale. The legacy path
        // continues to wait for VIBA1, which may still rescale its local map.
        const bool slamMetricReady =
            fixedScaleImuBootstrap
                ? snapshotVisualMetricWorldInstalled && slamImuInitialized
                : !options.depth.empty() || (useImu && slamImuBa1);
        DeferredUpdateFrame deferredFrame;
        if (finalizedBridgeReplayEnabled) {
            deferredFrame.frame_index = rgb.index;
            deferredFrame.timestamp = timestamp;
            deferredFrame.metric_ready = slamMetricReady;
            deferredFrame.map_id = localMapId ==
                    std::numeric_limits<unsigned long>::max()
                ? std::numeric_limits<uint64_t>::max()
                : static_cast<uint64_t>(localMapId);
            deferredFrame.coordinate_revision = localCoordinateRevision;
            deferredFrame.visual_recovery_epoch = visualRecoveryEpoch;
            deferredFrame.bridge_generation = bridge.Generation();
            deferredFrame.local_pose_valid = slamPropagationPoseUsable;
            if (deferredFrame.local_pose_valid) {
                deferredFrame.camera_from_local = slamCameraFromLocal;
            }
        }
        if (previousMetricReady && !slamMetricReady) {
            coordinateReset.Observe(
                ORB_SLAM3::SlamCoordinateResetCause::METRIC_SCALE_LOST);
            currentLocalMapInitKfId =
                std::numeric_limits<unsigned long>::max();
        }
        previousMetricReady = slamMetricReady;
        // A pose-continuity reset does not make an already completed VIBA2
        // become incomplete.  Clearing this latch on every bridge reset made
        // the same VIBA2 transition get counted again on a later pose jump.
        // A missing map is the only case where the observed BA2 state is no
        // longer meaningful.
        if (!currentLocalMap) {
            previousImuBa2 = false;
        }
        const bool imuBa2JustCompleted = slamImuBa2 && !previousImuBa2;
        previousImuBa2 = slamImuBa2;
        if (imuBa2JustCompleted && bridge.Valid()) {
            // VIBA2 can rescale and globally adjust every local keyframe and
            // MapPoint. Anchors measured in the pre-BA2 coordinates must not
            // survive that coordinate-frame revision.
            coordinateReset.Observe(
                ORB_SLAM3::SlamCoordinateResetCause::IMU_BA2_COMPLETED);
            ++imuBa2CoordinateResets;
        }
        // Validate the published pose/map generation before any permanent-map
        // lifecycle evidence or bridge anchor can be applied. Keep the map
        // update mutex until all coordinate-dependent work for this frame has
        // finished so an optimizer cannot invalidate the snapshot between
        // this check and a persistent mutation.
        std::unique_lock<std::mutex> snapshotMapLock;
        if (!slamSnapshot.valid) {
            // Observe this after the recovery epoch so the diagnostic reason
            // remains "slam_visual_recovery" when both happen together,
            // matching the previous reporting behavior.
            coordinateReset.Observe(
                ORB_SLAM3::SlamCoordinateResetCause::SNAPSHOT_MISSING);
        }
        if (slamSnapshot.valid) {
            if (!slam.LockTrackingFrameSnapshotIfCurrent(
                    slamSnapshot, &snapshotMapLock)) {
                coordinateReset.Observe(
                    ORB_SLAM3::SlamCoordinateResetCause::
                        SNAPSHOT_INVALIDATED);
            }
        }
        // A recovered pose or a one-frame jump invalidates relative motion
        // for this frame, but the installed Atlas/reference relationship
        // remains valid. Coordinate-changing events set both flags.
        const bool localCoordinatesReset = coordinateReset.ResetBridge();
        const bool relativeAnchorMustReset =
            ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
                coordinateReset, independentCoordinateMode,
                relativeAnchorValid,
                currentLocalMap != nullptr,
                static_cast<std::uint64_t>(relativeAnchorMapId),
                relativeAnchorCoordinateRevision,
                static_cast<std::uint64_t>(localMapId),
                localCoordinateRevision);
        if (relativeAnchorMustReset ||
            (slamRecoveryEvent && !independentCoordinateMode)) {
            // A pose jump alone does not change the local map generation in
            // independent mode, so a matching anchor can survive it. Actual
            // map/revision changes and other coordinate-invalidating events
            // still discard the anchor.
            relativeAnchorValid = false;
        }
        // A successful map match must be able to restart a relative chain
        // after an Atlas revision even when ordinary visual tracking is lost.
        // The predicted pose supplies only this chain's local gauge; the next
        // independently verified match supplies motion. Held poses and invalid
        // inertial state cannot seed this recovery, and slamValid remains the
        // stricter visual-evidence gate for every map-update path below.
        const auto* anchorInterval = slamSnapshot.imu_from_previous.get();
        const bool anchorImuStateValid = slamSnapshot.velocity_valid &&
            slamSnapshot.imu_bias_valid && anchorInterval &&
            std::isfinite(timestamp) &&
            std::isfinite(anchorInterval->dT) && anchorInterval->dT > 0.0f &&
            anchorInterval->C.allFinite() && anchorInterval->dR.allFinite() &&
            anchorInterval->dV.allFinite() && anchorInterval->dP.allFinite();
        const bool predictionCanSeedRelativeAnchor =
            ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                independentCoordinateMode, slamState,
                slamSnapshot.valid && slamSnapshot.pose_valid &&
                    slamCameraFromLocal.matrix().allFinite(),
                slamSnapshot.pose_is_unverified_hold,
                slamSnapshot.imu_initialized, anchorImuStateValid);
        if (!priorMapObservationsEnabled && priorUsable && (slamValid || predictionCanSeedRelativeAnchor) &&
            snapshotMapLock.owns_lock() && currentLocalMap &&
            localMapId != std::numeric_limits<unsigned long>::max() &&
            (!slamRecoveryEvent || independentCoordinateMode) &&
            prior.T_camera_map.matrix().allFinite() &&
            slamCameraFromLocal.matrix().allFinite()) {
            // Reset stale coordinates before capturing this frame's anchor,
            // so the event cannot clear a freshly sampled current-generation
            // pose. Keep it until a sufficiently spaced factor was applied.
            const bool mapLabelChanged = relativeAnchorValid &&
                priorMapLabel != relativeAnchorMapLabel;
            const bool startNewAnchor = !relativeAnchorValid || mapLabelChanged;
            const bool refreshAfterFactor = relativeAnchorValid &&
                relativeConstraintQueuedThisFrame &&
                relativeConstraintBaselineReadyThisFrame &&
                relativeConstraintAppliedThisFrame;
            if (startNewAnchor || refreshAfterFactor) {
                if (startNewAnchor) {
                    ++relativeAnchorInitializations;
                    if (predictionCanSeedRelativeAnchor) {
                        std::cout << "[visual-localization] relative recovery anchor: frame="
                                  << rgb.index << " map_id=" << localMapId
                                  << " revision=" << localCoordinateRevision
                                  << " state=" << slamState << std::endl;
                    }
                } else {
                    ++relativeAnchorRefreshes;
                }
                relativeAnchorValid = true;
                relativeAnchorFrameId = rgb.index;
                relativeAnchorCameraFromMap = prior.T_camera_map;
                relativeAnchorCameraFromLocal = slamCameraFromLocal;
                relativeAnchorMapLabel = priorMapLabel;
                relativeAnchorMapId = localMapId;
                relativeAnchorCoordinateRevision = localCoordinateRevision;
                relativeAnchorInliers = std::max(0, prior.inliers);
                relativeAnchorReprojectionRmse =
                    std::isfinite(prior.reprojection_rmse)
                        ? std::max(0.0, static_cast<double>(prior.reprojection_rmse))
                        : std::numeric_limits<double>::quiet_NaN();
                relativeAnchorRecoveryEpoch = visualRecoveryEpoch;
                if (prior.pose_information_valid &&
                    prior.pose_covariance.allFinite()) {
                    relativeAnchorCovariance = 0.5 *
                        (prior.pose_covariance + prior.pose_covariance.transpose());
                    relativeAnchorInformation = prior.pose_information;
                } else {
                    relativeAnchorCovariance = Eigen::Matrix<double,6,6>::Identity();
                    relativeAnchorInformation = Eigen::Matrix<double,6,6>::Identity();
                }
            }
        }
        // A coordinate revision can also be produced by an optimizer changing
        // the numeric pose representation inside the same Atlas.  Once that
        // Atlas has been installed in the persistent map frame, this does not
        // undo the installed world relationship.  True map replacement,
        // reinitialization, metric loss, or an invalid snapshot still does.
        const bool sameInstalledAtlas =
            (atlasReferenceInstalled ||
             (fixedScaleImuBootstrap && visualMetricWorldInstalled)) &&
            currentLocalMap && currentLocalMap == atlasReferenceMap &&
            localMapId == atlasReferenceMapId;
        const bool installedAtlasCoordinateCorrection =
            ORB_SLAM3::SlamInstalledAtlasCorrectionPreservesReference(
                coordinateReset, sameInstalledAtlas);
        if (localCoordinatesReset) {
            // The local motion used by projection recovery belongs to the
            // previous coordinate generation.  A same-Atlas optimizer
            // correction is different: the persistent map frame is still
            // valid, so retain the last map-frame seed and only discard the
            // local relative increment.  This lets the next frame continue
            // from the installed world instead of forcing a fresh bridge.
            projectionMotionValid = false;
            if (!installedAtlasCoordinateCorrection) {
                projectionRecoveryPoseValid = false;
                latestReferencePriorValid = false;
            }
        }
        const bool atlasCoordinateFrameInvalidated =
            coordinateReset.InvalidateAtlasReference() &&
            !installedAtlasCoordinateCorrection;
        const bool installedAtlasReferenceInvalidated =
            atlasCoordinateFrameInvalidated && atlasReferenceInstalled;
        if (fixedScaleImuBootstrap && currentLocalMap) {
            const uint64_t readinessMapId =
                static_cast<uint64_t>(currentLocalMap->GetId());
            const bool readinessInvalidated =
                coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::MAP_CHANGED) ||
                coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED) ||
                coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::METRIC_SCALE_LOST) ||
                coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::IMU_BA2_COMPLETED) ||
                coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::SNAPSHOT_INVALIDATED) ||
                (atlasCoordinateFrameInvalidated &&
                 !installedAtlasCoordinateCorrection);
            if (readinessInvalidated) {
                // A metric solve can be invalidated without advancing the
                // Atlas revision.  Remove the old readiness explicitly so a
                // later scan-end pass cannot mistake that same revision for a
                // still-valid fixed-scale world.
                fixedScaleImuReadyMapRevisions.erase(readinessMapId);
            } else if (installedAtlasCoordinateCorrection &&
                       slamMetricReady) {
                // A same-Atlas numeric correction preserves the installed
                // metric world. Rebind the existing readiness to the new
                // coordinate generation instead of silently falling back to
                // Sim(3) for a harmless revision increment.
                const auto ready =
                    fixedScaleImuReadyMapRevisions.find(readinessMapId);
                if (ready != fixedScaleImuReadyMapRevisions.end()) {
                    ready->second = localCoordinateRevision;
                }
            }
        }
        // A same-Atlas optimizer revision changes the numeric pose values in
        // the snapshot.  Rebase the projection seed to that corrected pose;
        // otherwise the next local search compares the new frame generation
        // with a prediction from the old one.  Keep this limited to a valid
        // persistent-frame snapshot.  A pose jump, map replacement, or
        // invalid snapshot must still invalidate the seed below.
        const bool rebaseInstalledProjectionSeed =
            installedAtlasCoordinateCorrection &&
            coordinateReset.Observed(
                ORB_SLAM3::SlamCoordinateResetCause::
                    COORDINATE_REVISION_CHANGED) &&
            !coordinateReset.Observed(
                ORB_SLAM3::SlamCoordinateResetCause::POSE_JUMP) &&
            slamSnapshot.valid && slamSnapshot.persistent_map_pose_valid &&
            slamPropagationPoseUsable && sameInstalledAtlas &&
            slamSnapshot.camera_from_local.matrix().allFinite();
        if (rebaseInstalledProjectionSeed) {
            projectionRecoveryCameraFromMap =
                slamSnapshot.camera_from_local;
            projectionRecoveryPoseValid = true;
            projectionMotionValid = false;
        }
        if (localCoordinatesReset) {
            ++coordinateResetEvents;
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::MAP_CHANGED)) {
                ++mapReplacementEvents;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::MAP_CHANGED) ||
                coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED)) {
                ++activeMapRebuildEvents;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED)) {
                ++coordinateRevisionEvents;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED)) {
                ++initialKeyframeChanges;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::VISUAL_RECOVERY)) {
                ++visualRecoveryResets;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::POSE_JUMP)) {
                ++poseJumpResets;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::SNAPSHOT_MISSING) ||
                coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::SNAPSHOT_INVALIDATED)) {
                ++snapshotResetEvents;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::METRIC_SCALE_LOST)) {
                ++metricScaleResetEvents;
            }
            if (coordinateReset.Observed(
                    ORB_SLAM3::SlamCoordinateResetCause::IMU_BA2_COMPLETED)) {
                ++imuBa2ResetEvents;
            }
        }
        // This is deliberately narrower than coordinateResetEvents: it only
        // counts a real loss of a previously installed persistent-frame
        // relationship, rather than every pre-installation SLAM reset.
        if (installedAtlasReferenceInvalidated) {
            ++atlasReferenceInvalidationEvents;
        }
        const std::string bridgeResetReason =
            coordinateReset.PrimaryReason();
        // A same-Atlas backend correction can change the numeric SLAM pose
        // without changing the robot's physical motion. Keep the last
        // persistent-frame pose as a continuity anchor and start a new local
        // relative-motion chain from the corrected snapshot. True map
        // replacement/reinitialization still invalidates this chain.
        const bool preserveStitchedContinuity = localCoordinatesReset &&
            slamPropagationPoseUsable && currentLocalMap && stitchedPoseValid &&
            ORB_SLAM3::SlamCoordinateResetPreservesPoseContinuity(
                coordinateReset.PrimaryCause()) &&
            (coordinateReset.PrimaryCause() !=
                 ORB_SLAM3::SlamCoordinateResetCause::POSE_JUMP ||
             !atlasCoordinateFrameInvalidated);
        if (localCoordinatesReset) {
            // ORB-SLAM can clear an active map without changing its map ID.
            // A new initial keyframe or loss of metric readiness means
            // the local coordinates no longer share the old bridge.
            sessionSubmaps.CloseActiveSegment();
            if (alternateSessionSubmaps) {
                alternateSessionSubmaps->CloseActiveSegment();
            }
            if (!installedAtlasCoordinateCorrection) {
                bridge.Reset();
            }
            if (atlasCoordinateFrameInvalidated) {
                if (atlasReferenceInstalled) {
                    ++atlasReferenceInvalidations;
                }
                atlasReferenceInstalled = false;
                if (fixedScaleImuBootstrap)
                    visualMetricWorldInstalled = false;
                atlasReferenceMap = nullptr;
                atlasReferenceMapId =
                    std::numeric_limits<unsigned long>::max();
            }
            ++localMapResets;
            if (finalizedBridgeReplayEnabled) {
                deferredFrame.coordinate_reset = true;
                deferredFrame.update_eligible = false;
            }
        }

        // Optional continuous metric backend. It consumes the published SLAM
        // state, exact raw frame preintegration, and accepted map pixels in a
        // single transactional graph. Any coordinate boundary restarts the
        // graph instead of stitching two unrelated local worlds.
        mapVioPoseValid = false;
        if (mapVioBackend) {
            const int continuityFrame = mapVioLastFrame >= 0
                ? mapVioLastFrame
                : (mapVioBootstrapFrames.empty() ? -1 :
                    static_cast<int>(mapVioBootstrapFrames.back().input.initial_state.frame_id));
            const uint64_t snapshotMapId = static_cast<uint64_t>(slamSnapshot.map_id);
            const bool bootstrapGenerationChanged =
                !mapVioBootstrapFrames.empty() &&
                (mapVioBootstrapFrames.back().map_id != snapshotMapId ||
                 mapVioBootstrapFrames.back().coordinate_revision !=
                     slamSnapshot.coordinate_revision ||
                 mapVioBootstrapFrames.back().recovery_epoch !=
                     slamSnapshot.visual_recovery_epoch);
            const bool activeGenerationChanged = mapVioLastFrame >= 0 &&
                (mapVioSegmentMapId != snapshotMapId ||
                 mapVioSegmentRevision != slamSnapshot.coordinate_revision ||
                 mapVioSegmentRecoveryEpoch !=
                     slamSnapshot.visual_recovery_epoch);
            if (localCoordinatesReset ||
                bootstrapGenerationChanged || activeGenerationChanged ||
                (continuityFrame >= 0 && rgb.index != continuityFrame + 1)) {
                AccumulateMapVioBackendHistory(
                    mapVioBackend.get(), &mapVioHistoryRows);
                mapVioBackend->Reset();
                mapVioLastFrame = -1;
                mapVioBootstrapFrames.clear();
                mapVioSegmentMapId = std::numeric_limits<uint64_t>::max();
                mapVioSegmentRevision = std::numeric_limits<uint64_t>::max();
                mapVioSegmentRecoveryEpoch = std::numeric_limits<uint64_t>::max();
            }
            const bool mapVioMetricCoordinatesReady = slamMetricReady;
            const bool hasPreviousMapVioFrame = mapVioLastFrame >= 0 ||
                !mapVioBootstrapFrames.empty();
            const bool slamPoseReady = slamSnapshot.valid &&
                slamSnapshot.pose_valid &&
                !slamSnapshot.pose_is_unverified_hold &&
                mapVioMetricCoordinatesReady;
            bool segmentGravityReady = true;
            if (slamPoseReady && !hasPreviousMapVioFrame &&
                !(fixedScaleImuBootstrap && !slamMetricReady)) {
                std::string gravityError;
                segmentGravityReady = mapVioBackend->SetGravity(
                    slamSnapshot.gravity_world.cast<double>(), &gravityError);
                if (!segmentGravityReady &&
                    EnvironmentInt("ROOM_MAPPING_MAP_VIO_DEBUG", 0) != 0) {
                    std::cerr << "[visual-localization] cannot initialize "
                                 "Map-VIO gravity: " << gravityError << std::endl;
                }
            }
            const bool backendInputReady = slamPoseReady && segmentGravityReady &&
                (!hasPreviousMapVioFrame || slamSnapshot.imu_from_previous);
            if (backendInputReady) {
                ORB_SLAM3::MapVioBackend::FrameInput backendInput;
                backendInput.metric_ready = true;
                backendInput.initial_state.frame_id =
                    static_cast<uint64_t>(rgb.index);
                backendInput.initial_state.timestamp = timestamp;
                const Sophus::SE3d cameraFromOdom =
                    slamSnapshot.camera_from_local.cast<double>();
                backendInput.initial_state.odom_from_body =
                    cameraFromOdom.inverse() *
                    mapVioConfig.calibration.mTbc.cast<double>().inverse();
                if (slamSnapshot.velocity_valid)
                    backendInput.initial_state.velocity_odom =
                        slamSnapshot.velocity.cast<double>();
                if (slamSnapshot.imu_bias_valid)
                    backendInput.initial_state.bias = slamSnapshot.imu_bias;
                if (hasPreviousMapVioFrame)
                    backendInput.imu_from_previous =
                        slamSnapshot.imu_from_previous;
                PopulateMapVioVisualObservations(
                    slamSnapshot, prior, priorUsable, rgb.index,
                    mapVioConfig.calibration.mTbc.cast<double>(),
                    &backendInput);
                if (fixedScaleImuBootstrap && !slamMetricReady) {
                    MapVioBootstrapFrame cached;
                    cached.map_id = static_cast<uint64_t>(slamSnapshot.map_id);
                    cached.coordinate_revision =
                        slamSnapshot.coordinate_revision;
                    cached.recovery_epoch =
                        slamSnapshot.visual_recovery_epoch;
                    cached.input = std::move(backendInput);
                    if (mapVioBootstrapFrames.size() >=
                        kMaximumMapVioBootstrapFrames) {
                        mapVioBootstrapFrames.clear();
                        ++mapVioBootstrapWindowResets;
                        std::cerr << "[visual-localization] fixed-scale IMU "
                                     "is still pending; restarting the bounded "
                                     "Map-VIO cache at frame " << rgb.index
                                  << " after "
                                  << kMaximumMapVioBootstrapFrames
                                  << " frames" << std::endl;
                    }
                    if (mapVioBootstrapFrames.empty())
                        cached.input.imu_from_previous.reset();
                    mapVioBootstrapFrames.push_back(std::move(cached));
                } else {
                    ORB_SLAM3::MapVioBackend::Result candidate;
                    std::string backendError;
                    if (mapVioBackend->Process(backendInput, &candidate,
                                               &backendError, false)) {
                        mapVioLastFrame = rgb.index;
                        mapVioSegmentMapId = snapshotMapId;
                        mapVioSegmentRevision =
                            slamSnapshot.coordinate_revision;
                        mapVioSegmentRecoveryEpoch =
                            slamSnapshot.visual_recovery_epoch;
                        mapVioPoseValid = candidate.local_valid &&
                            candidate.camera_from_odom.matrix().allFinite();
                        if (mapVioPoseValid) {
                            mapVioResult = candidate;
                            ++mapVioAcceptedFrames;
                        }
                    } else {
                        ++mapVioRejectedFrames;
                        AccumulateMapVioBackendHistory(
                            mapVioBackend.get(), &mapVioHistoryRows);
                        mapVioBackend->Reset();
                        mapVioLastFrame = -1;
                        mapVioBootstrapFrames.clear();
                        mapVioSegmentMapId =
                            std::numeric_limits<uint64_t>::max();
                        mapVioSegmentRevision =
                            std::numeric_limits<uint64_t>::max();
                        mapVioSegmentRecoveryEpoch =
                            std::numeric_limits<uint64_t>::max();
                        if (EnvironmentInt("ROOM_MAPPING_MAP_VIO_DEBUG", 0) != 0)
                            std::cerr << "[visual-localization] map VIO frame "
                                      << rgb.index << " rejected: " << backendError
                                      << std::endl;
                    }
                }
            }
        }

        if (onlineMapVioEnabled) {
            ORB_SLAM3::MapVioBackend::Result onlineResult;
            if (slam.GetOnlineMapVioSnapshot(&onlineResult, false) &&
                onlineResult.local_valid && onlineResult.tracker_state_applied &&
                std::abs(onlineResult.state.timestamp - timestamp) < 1e-5) {
                mapVioResult = std::move(onlineResult);
                mapVioPoseValid = true;
                ++mapVioAcceptedFrames;
            }
        }

        // A finite PnP solution can still coincide with a SLAM coordinate
        // reset detected later in the frame. Treat such a frame as read-only
        // for every persistent-map arm. Otherwise an invalidated frame could
        // age or reactivate landmarks even though its geometric observations
        // are correctly excluded from map fusion below.
        // The fixed-scale path admits persistent evidence only from the
        // current, locked map generation after the inertial solve succeeds.
        // Independent PnP poses remain available for localization while the
        // visual world is waiting for IMU initialization.
        const bool fixedScaleUpdateReady = !fixedScaleImuBootstrap ||
            (slamMetricReady && atlasReferenceInstalled &&
             visualMetricWorldInstalled && !localCoordinatesReset &&
             !atlasCoordinateFrameInvalidated && snapshotMapLock.owns_lock());
        ORB_SLAM3::VisualFeatureMap* lifecycleEvidenceMap =
            SelectLifecycleEvidenceMap(priorSelection.source);
        const auto ApplyPersistentFrameEvidence = [&]() -> bool {
        if (!independentCoordinateMode && fixedScaleUpdateReady && beliefAdapter &&
            backendSynchronized && priorUsable &&
            !localCoordinatesReset && queryFeaturesReady &&
            rgb.index - lastBeliefViewFrame >= options.minimum_update_frame_gap) {
            ORB_SLAM3::ObservationDelta::KeyFrameView beliefView;
            if (ORB_SLAM3::FeatureMapBeliefAdapter::MakeView(
                    runtime.camera, prior.T_camera_map.matrix(),
                    queryFeatures.keypoints, queryFeatures.descriptors, &beliefView)) {
                beliefViews.push_back(std::move(beliefView));
                beliefViewFrameIndices.insert(rgb.index);
                lastBeliefViewFrame = rgb.index;
            }
        }
        if (!independentCoordinateMode && fixedScaleUpdateReady && queryUpdateEnabled &&
            options.lifecycle_updates &&
            backendSynchronized && priorUsable &&
            !localCoordinatesReset && lifecycleEvidenceMap) {
            ORB_SLAM3::VisualFeatureLifecycleEvidenceVector lifecycleEvidence =
                prior.lifecycle_evidence;
            for (ORB_SLAM3::VisualFeatureLifecycleEvidence& item :
                 lifecycleEvidence) {
                item.timestamp = timestamp;
                item.frame_index = rgb.index;
                item.source_id = lifecycleSourceId;
            }
            if (!QueueLifecycleEvidence(
                    lifecycleEvidenceMap, lifecycleEvidence, lifecycleConfig,
                    &lifecycleFrame, LifecycleReportBucket::PRIMARY, &error)) {
                std::cerr << "[visual-localization] lifecycle evidence failed: "
                          << error << std::endl;
                if (options.deterministic_step) slam.EndDeterministicStep();
                slam.Shutdown();
                return false;
            }
            if (lifecycleViewpointAbMap &&
                !QueueLifecycleEvidence(
                    lifecycleViewpointAbMap.get(), lifecycleEvidence,
                    lifecycleViewpointAbConfig, &lifecycleViewpointAbFrame,
                    LifecycleReportBucket::VIEWPOINT_AB, &error)) {
                std::cerr << "[visual-localization] lifecycle viewpoint A/B "
                             "evidence failed: " << error << std::endl;
                if (options.deterministic_step) slam.EndDeterministicStep();
                slam.Shutdown();
                return false;
            }
        }
            return true;
        };
        if (slamMetricReady) ++metricReadyFrames;
        if (slamImuInitialized) ++imuInitializedFrames;
        if (slamImuBa1) ++imuBa1Frames;
        if (slamImuBa2) ++imuBa2Frames;

        const ORB_SLAM3::VisualLocalizationState mode =
            stateMachine.Update(priorUsable);
        const std::string modeName =
            ORB_SLAM3::VisualLocalizationStateName(mode);
        if (modeName != previousMode) {
            ++stateTransitions;
            previousMode = modeName;
        }
        if (priorUsable) ++priorAcceptedCount;
        const bool priorReferenceSupportSufficient =
            localizerConfig.minimum_reference_inliers_for_update <= 0 ||
            !prior.appended_landmark_boundary_known ||
            prior.reference_landmark_inliers < 0 ||
            prior.reference_landmark_inliers >=
                localizerConfig.minimum_reference_inliers_for_update;
        if (!simpleWholeScanUpdate && postScanOnlyMapUpdateMode && queryUpdateEnabled && priorUsable &&
            priorReferenceSupportSufficient && slamValid &&
            SelectLifecycleEvidenceMap(priorSelection.source) == primaryUpdateMap &&
            slamSnapshot.descriptors.type() == CV_8U && slamSnapshot.descriptors.cols == 32) {
            // Cache accepted old-map image measurements only. Appearance
            // learning has no local XYZ dependency and estimates no gauge.
            ORB_SLAM3::PostScanAppearanceUpdate::Frame appearanceFrame;
            appearanceFrame.camera_from_map = prior.T_camera_map;
            appearanceFrame.source_id = lifecycleSourceId;
            appearanceFrame.frame_index = rgb.index;
            appearanceFrame.timestamp = timestamp;
            for (const auto& measurement : prior.map_observations) {
                if (!measurement.IsFinite() || measurement.query_feature_index < 0 ||
                    measurement.feature_index < 0 ||
                    measurement.query_feature_index >= slamSnapshot.descriptors.rows ||
                    static_cast<std::size_t>(measurement.query_feature_index) >= slamSnapshot.keypoints.size() ||
                    static_cast<std::size_t>(measurement.feature_index) >= primaryBaseFeatureCount) continue;
                const auto& keypoint = slamSnapshot.keypoints[measurement.query_feature_index];
                if (!std::isfinite(keypoint.pt.x) || !std::isfinite(keypoint.pt.y) ||
                    (measurement.pixel - Eigen::Vector2f(keypoint.pt.x, keypoint.pt.y)).norm() > 0.5f) continue;
                ORB_SLAM3::PostScanAppearanceUpdate::Match match;
                match.feature_index = static_cast<std::size_t>(measurement.feature_index);
                match.pixel = Eigen::Vector2f(keypoint.pt.x, keypoint.pt.y);
                match.octave = keypoint.octave;
                match.descriptor = slamSnapshot.descriptors.row(measurement.query_feature_index).clone();
                appearanceFrame.matches.push_back(std::move(match));
            }
            if (independentCoordinateMode && options.lifecycle_updates) {
                ORB_SLAM3::PostScanReferenceChangeAudit::Frame referenceFrame;
                referenceFrame.matched_inliers = appearanceFrame;
                referenceFrame.keypoints = slamSnapshot.keypoints;
                referenceFrame.descriptors = slamSnapshot.descriptors.clone();
                postScanReferenceFrames.push_back(std::move(referenceFrame));
            }
            postScanAppearanceFrames.push_back(std::move(appearanceFrame));
        }
        if (fixedScaleUpdateReady && anchoredTrackUpdate &&
            queryUpdateEnabled && options.depth.empty() &&
            runtime.pinhole_camera && priorUsable && priorReferenceSupportSufficient &&
            backendSynchronized && !localCoordinatesReset && slamValid &&
            slamSnapshot.descriptors.type() == CV_8U && slamSnapshot.descriptors.cols == 32) {
            // SLAM supplies track identities and real image measurements.
            // Independently measured global camera poses reconstruct geometry
            // after the scan; no local-to-map scale or query GT is used here.
            const Sophus::SE3f mapFromCamera = prior.T_camera_map.inverse();
            const std::size_t count = std::min(slamSnapshot.landmarks.size(),
                std::min(slamSnapshot.keypoints.size(),
                         static_cast<std::size_t>(slamSnapshot.descriptors.rows)));
            std::size_t collected = 0;
            for (std::size_t index = 0; index < count && collected < maximumObservationsPerFrame &&
                 anchoredTrackObservations.size() < options.maximum_update_observations; ++index) {
                const auto& landmark = slamSnapshot.landmarks[index];
                if (!landmark.present || !landmark.valid ||
                    landmark.id == ORB_SLAM3::kInvalidVisualTrackId) continue;
                ORB_SLAM3::VisualFeatureObservation observation;
                const auto& pixel = slamSnapshot.keypoints[index].pt;
                observation.pixel = Eigen::Vector2f(pixel.x, pixel.y);
                observation.octave = slamSnapshot.keypoints[index].octave;
                observation.inverse_sigma2 = std::pow(
                    runtime.orb_scale_factor,
                    -2.0f * static_cast<float>(std::max(0, observation.octave)));
                observation.camera_center = mapFromCamera.translation();
                observation.map_from_camera_rotation = mapFromCamera.rotationMatrix();
                observation.has_camera_center = true;
                observation.has_projection_geometry = true;
                observation.descriptor = slamSnapshot.descriptors.row(index).clone();
                observation.frame_index = rgb.index;
                observation.timestamp = timestamp;
                observation.source_id = lifecycleSourceId;
                observation.track_id = landmark.id;
                observation.segment_id = slamSnapshot.map_id;
                observation.bridge_generation = std::numeric_limits<uint64_t>::max() - 1;
                observation.geometry_source = ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
                observation.anchor_age_frames = 0;
                // A conservative pose-noise floor, not a GT-derived estimate.
                observation.bridge_translation_uncertainty_m = 0.10f;
                anchoredTrackObservations.push_back(std::move(observation));
                ++collected;
            }
        }
        ORB_SLAM3::GlobalAnchorUpdate bridgeUpdate;
        ORB_SLAM3::GlobalAnchorUpdate bootstrapUpdate;
        bool bootstrapAnchorAttempted = false;
        bool bootstrapAnchorAccepted = false;
        bool bootstrapResetThisFrame = false;
        std::string bootstrapPairReason = snapshotVisualMetricWorldInstalled
            ? "visual_metric_world_already_installed" : "bootstrap_disabled";
        if (visualBootstrapEnabled &&
            (!fixedScaleImuBootstrap || !snapshotVisualMetricWorldInstalled)) {
            // A bootstrap is estimated only from uninjected local poses, then
            // frozen. Fused poses must not validate their own coordinate fit.
            if (localCoordinatesReset || !slamSnapshot.valid ||
                visualBootstrapMapId != slamSnapshot.map_id ||
                visualBootstrapRevision != slamSnapshot.coordinate_revision ||
                visualBootstrapRecoveryEpoch != slamSnapshot.visual_recovery_epoch) {
                visualBootstrap.Reset();
                visualBootstrapFrozen = false;
                bootstrapResetThisFrame = true;
            }
            visualBootstrapMapId = slamSnapshot.map_id;
            visualBootstrapRevision = slamSnapshot.coordinate_revision;
            visualBootstrapRecoveryEpoch = slamSnapshot.visual_recovery_epoch;
            if (!visualBootstrapFrozen && !globalPosePriorQueuedThisFrame &&
                backendSynchronized && !localCoordinatesReset && priorUsable && slamValid) {
                ORB_SLAM3::GlobalAnchorObservation bootstrapAnchor;
                bootstrapAnchor.prior_camera_from_map = prior.T_camera_map;
                bootstrapAnchor.slam_camera_from_local = slamCameraFromLocal;
                bootstrapAnchor.inliers = prior.inliers;
                bootstrapAnchor.reprojection_rmse_px = prior.reprojection_rmse;
                bootstrapAnchor.frame_index = rgb.index;
                bootstrapAnchor.timestamp = timestamp;
                bootstrapAnchorAttempted = true;
                bootstrapAnchorAccepted =
                    visualBootstrap.AddAnchor(bootstrapAnchor, &bootstrapUpdate);
                bootstrapPairReason = bootstrapAnchorAccepted
                    ? "accepted_waiting_for_fit" : "anchor_rejected:" + bootstrapUpdate.rejection_reason;
                if (visualBootstrap.VisualBootstrapUsable()) {
                    visualBootstrapMapFromLocal = visualBootstrap.ProvisionalSimilarityMapFromLocal();
                    visualBootstrapScale = visualBootstrap.ProvisionalSimilarityScale();
                    visualBootstrapFrozen = true;
                    bootstrapPairReason = "independent_visual_fit_ready";
                    std::cout << "[visual-localization] "
                              << (fixedScaleImuBootstrap
                                      ? "visual metric Sim(3) candidate: frame="
                                      : "visual-factor bootstrap: frame=")
                              << rgb.index << " scale=" << visualBootstrapScale
                              << " rmse=" << visualBootstrap.SimilarityRmseM()
                              << " map_span=" << visualBootstrap.PriorTrajectorySpanM()
                              << " priors_so_far=" << visualBootstrapPriors << std::endl;
                }
            } else {
                if (visualBootstrapFrozen) bootstrapPairReason = "fit_already_frozen";
                else if (globalPosePriorQueuedThisFrame) bootstrapPairReason = "prior_injected_skip_fit";
                else if (!backendSynchronized) bootstrapPairReason = "backend_not_synchronized";
                else if (localCoordinatesReset) bootstrapPairReason = "coordinate_reset:" + bridgeResetReason;
                else if (!priorUsable) bootstrapPairReason = "prior_not_usable_after_quality_temporal_slam_gate";
                else if (!slamValid) bootstrapPairReason = "slam_pose_invalid_or_tracking_state";
                else bootstrapPairReason = "pair_gate_not_met";
                if (!visualBootstrapFrozen) visualBootstrap.Tick();
            }
        }
        if (fixedScaleImuBootstrap && prior.accepted) {
            if (bootstrapAnchorAccepted && !visualBootstrapFrozen) {
                if (visualBootstrap.WindowSize() <
                    static_cast<std::size_t>(visualBootstrapConfig.minimum_anchors))
                    bootstrapPairReason = "insufficient_independent_anchors";
                else if (!visualBootstrap.ScaleObservable()) bootstrapPairReason = "scale_not_observable";
                else if (visualBootstrap.ScalePairCount() < visualBootstrapConfig.minimum_scale_pairs)
                    bootstrapPairReason = "insufficient_scale_pairs";
                else if (visualBootstrap.PriorTrajectorySpanM() < 0.5f)
                    bootstrapPairReason = "insufficient_map_baseline";
                else if (!visualBootstrap.SimilarityFitValid()) bootstrapPairReason = "similarity_fit_unavailable";
                else if (visualBootstrap.SimilarityRmseM() > visualBootstrapConfig.maximum_similarity_rmse_m)
                    bootstrapPairReason = "similarity_fit_residual";
                else if (visualBootstrap.RotationRmseDeg() > visualBootstrapConfig.maximum_rotation_residual_deg)
                    bootstrapPairReason = "rotation_fit_residual";
                else if (!visualBootstrap.ScaleValidated()) bootstrapPairReason = "scale_not_validated";
                else if (!visualBootstrap.Stable()) bootstrapPairReason = "fit_stability_warmup";
            }
            std::cout << "[visual-localization] independent visual bootstrap pair: "
                      << "frame=" << rgb.index << " map_id=" << localMapId
                      << " revision=" << localCoordinateRevision
                      << " recovery_epoch=" << visualRecoveryEpoch
                      << " slam_state=" << slamState
                      << " prior_usable=" << (priorUsable ? 1 : 0)
                      << " quality_rejected=" << (globalPriorQualityRejected ? 1 : 0)
                      << " temporal_rejected=" << (globalPriorTemporalRejected ? 1 : 0)
                      << " prior_queued=" << (globalPosePriorQueuedThisFrame ? 1 : 0)
                      << " coordinate_reset=" << (localCoordinatesReset ? 1 : 0)
                      << " reset=" << (bootstrapResetThisFrame ? 1 : 0)
                      << " attempted=" << (bootstrapAnchorAttempted ? 1 : 0)
                      << " accepted=" << (bootstrapAnchorAccepted ? 1 : 0)
                      << " window=" << visualBootstrap.WindowSize()
                      << " scale_pairs=" << visualBootstrap.ScalePairCount()
                      << " scale=" << visualBootstrap.EstimatedScale()
                      << " similarity_scale=" << visualBootstrap.SimilarityScale()
                      << " similarity_rmse=" << visualBootstrap.SimilarityRmseM()
                      << " rotation_rmse_deg=" << visualBootstrap.RotationRmseDeg()
                      << " local_span=" << visualBootstrap.LocalTrajectorySpanM()
                      << " map_span=" << visualBootstrap.PriorTrajectorySpanM()
                      << " state=" << ORB_SLAM3::GlobalAnchorStateName(visualBootstrap.State())
                      << " reason=" << bootstrapPairReason << std::endl;
        }
        // Absolute image-to-map measurements are independent of the online
        // bridge's readiness. Retain them for final replay even when tracking
        // or IMU initialization prevents using them online in this frame.
        if (finalizedBridgeReplayEnabled && priorUsable &&
            prior.T_camera_map.matrix().allFinite()) {
            deferredFrame.has_anchor = true;
            deferredFrame.anchor.prior_camera_from_map = prior.T_camera_map;
            deferredFrame.anchor.inliers = prior.inliers;
            deferredFrame.anchor.reprojection_rmse_px = prior.reprojection_rmse;
            deferredFrame.anchor.frame_index = rgb.index;
            deferredFrame.anchor.timestamp = timestamp;
        }
        if (!independentCoordinateMode && backendSynchronized &&
            !localCoordinatesReset && priorUsable &&
            slamValid &&
            slamMetricReady) {
            ORB_SLAM3::GlobalAnchorObservation anchor;
            anchor.prior_camera_from_map = prior.T_camera_map;
            anchor.slam_camera_from_local = slamCameraFromLocal;
            anchor.inliers = prior.inliers;
            anchor.reprojection_rmse_px = prior.reprojection_rmse;
            anchor.frame_index = rgb.index;
            anchor.timestamp = timestamp;
            if (finalizedBridgeReplayEnabled) {
                deferredFrame.has_anchor = true;
                deferredFrame.anchor = anchor;
            }
            // This bridge is reserved for placing reliability-gated map
            // update observations. It never rewrites the odometry states or
            // the Map-VIO trajectory in independent-coordinate mode.
            if (bridge.AddAnchor(anchor, &bridgeUpdate)) {
                ++bridgeAcceptedAnchors;
            } else {
                ++bridgeRejectedAnchors;
            }
            if (bridgeUpdate.reset_generation) ++bridgeGenerationResets;
        } else if (!independentCoordinateMode) {
            bridge.Tick();
        }
        if (!independentCoordinateMode) {
            if (bridge.Stable()) ++bridgeStableFrames;
            if (bridge.ScaleObservable()) ++bridgeScaleObservableFrames;
            if (bridge.ScaleValidated()) ++bridgeScaleValidatedFrames;
        }
        // In the legacy aligned-coordinate mode, fresh map poses continue to
        // refine the bridge after Atlas installation. In independent IMU
        // mode, this same bridge is kept only for map-update observations;
        // it never corrects or fills the local odometry trajectory.
        const bool effectiveBridgeStable = !independentCoordinateMode &&
            backendSynchronized && bridge.Stable();
        const Sophus::SE3f effectiveMapFromLocal =
            bridge.SimilarityMapFromLocal();
        const float effectiveBridgeScale = bridge.MapFromLocalScale();
        const float effectiveTranslationRmse = bridge.TranslationRmseM();
        const float effectiveRotationRmse = bridge.RotationRmseDeg();
        bool installAtlasAfterFrame = false;
        Sophus::SE3f atlasInstallMapFromLocal;
        float atlasInstallScale = 1.0f;
        bool atlasInstallReinitializeImu = false;
        const float bridgeScaleForInstallation =
            bridge.MapFromLocalScale();
        // Legacy monocular-inertial installation waits for BA2. The explicit
        // fixed-scale path instead installs independent visual scale first
        // and then solves the inertial state in that unchanged map frame.
        const bool atlasInstallBackendReady = !useImu || slamImuBa2;
        const bool inertialScaleCompatible =
            !useImu || !bridge.ScaleValidated() ||
            (std::isfinite(bridgeScaleForInstallation) &&
             std::abs(bridgeScaleForInstallation - 1.0f) <=
                 atlasInstallScaleTolerance);
        if (!mapVioExclusive && fixedScaleImuBootstrap && backendSynchronized &&
            !snapshotVisualMetricWorldInstalled && !localCoordinatesReset &&
            currentLocalMap && slamValid && visualBootstrapFrozen &&
            visualBootstrap.VisualBootstrapUsable() &&
            localMapId == visualBootstrapMapId &&
            localCoordinateRevision == visualBootstrapRevision &&
            visualRecoveryEpoch == visualBootstrapRecoveryEpoch &&
            visualBootstrapMapFromLocal.matrix().allFinite() &&
            std::isfinite(visualBootstrapScale) && visualBootstrapScale > 0.0f) {
            // This fit contains only independent, uninjected SLAM/PnP pairs.
            // Install its full scale and rotation before fixed-scale IMU
            // initialization; the System transaction discards stale inertial
            // state and keeps the verified visual map frame unchanged.
            installAtlasAfterFrame = true;
            atlasInstallMapFromLocal = visualBootstrapMapFromLocal;
            atlasInstallScale = visualBootstrapScale;
            atlasInstallReinitializeImu = true;
        } else if (!mapVioExclusive && !fixedScaleImuBootstrap &&
            backendSynchronized && !atlasReferenceInstalled &&
            !localCoordinatesReset &&
            currentLocalMap && slamValid && slamMetricReady &&
            atlasInstallBackendReady &&
            bridge.Stable() && bridge.MapFromLocal().matrix().allFinite() &&
            inertialScaleCompatible) {
            // The first stable bridge is the only event that is allowed to
            // move the live Atlas.  Keep the operation until the end of the
            // frame so the snapshot and local observations used above remain
            // internally consistent.
            installAtlasAfterFrame = true;
            atlasInstallMapFromLocal = bridge.MapFromLocal();
        } else if (!mapVioExclusive && !fixedScaleImuBootstrap &&
                   backendSynchronized && !atlasReferenceInstalled &&
                   !localCoordinatesReset && currentLocalMap && slamValid &&
                   slamMetricReady && atlasInstallBackendReady &&
                   bridge.Stable() && useImu &&
                   bridge.ScaleValidated() && !inertialScaleCompatible &&
                   rgb.index % 30 == 0) {
            std::cout << "[visual-localization] delaying Atlas installation "
                         "because bridge scale="
                      << bridgeScaleForInstallation << " differs from 1 by "
                      << std::abs(bridgeScaleForInstallation - 1.0f)
                      << " (tolerance=" << atlasInstallScaleTolerance
                      << ")" << std::endl;
        }
        if (backendSynchronized && !independentCoordinateMode) {
            // Session submaps consume this transform only when building a
            // persistent-map update; local SLAM poses remain in odometry.
            sessionSubmaps.UpdateBridge(
                bridge.Generation(), effectiveBridgeStable,
                effectiveMapFromLocal, effectiveTranslationRmse,
                effectiveRotationRmse, rgb.index, bridgeUpdate.accepted,
                effectiveBridgeScale);
            if (alternateSessionSubmaps) {
                alternateSessionSubmaps->UpdateBridge(
                    bridge.Generation(), effectiveBridgeStable,
                    effectiveMapFromLocal, effectiveTranslationRmse,
                    effectiveRotationRmse, rgb.index, bridgeUpdate.accepted,
                    effectiveBridgeScale);
            }
        }

        Sophus::SE3f selectedCameraFromMap;
        bool mapPoseValid = false;
        bool mapPoseTrusted = false;
        bool mapPoseProvisional = false;
        std::string poseSource = "none";
        // A good match during the recovery hysteresis is evidence for
        // relocalization, but it does not immediately take control away from
        // the fallback tracker.
        // An accepted PnP pose already belongs to the persistent map frame.
        // Recovery hysteresis still controls the navigation state and map
        // update policy, but must not hide the current frame's valid global
        // pose while waiting for repeated successes.
        // The fixed-scale path publishes a matched pose only after the
        // prior's map observations participated in the live pose optimizer.
        // Independent PnP remains an initialization/anchor measurement; it
        // never replaces that optimized state in the final pose stream.
        // Legacy operation retains its explicit raw-PnP fallback below.
        const bool bridgedSlamPoseInMap =
            slamValid && bridge.Stable() &&
            bridge.MapFromLocal().matrix().allFinite();
        // A fit may pass every geometric/scale gate on the last matching
        // frame, leaving no second update to finish STABLE warm-up. Allow it
        // to restore a missing trajectory chain for a bounded interval only.
        // This predicate never contributes to effectiveBridgeStable or the
        // permanent-map update policy, and Reset() invalidates its evidence.
        const bool validatedSimilarityTrajectoryUsable =
            backendSynchronized && !localCoordinatesReset &&
            !slamPoseJumpDetected && slamPropagationPoseUsable &&
            slamMetricReady && bridge.ValidatedSimilarityTrajectoryUsable(
                options.anchor_max_propagation_gap_frames);
        const bool canStitchLocal =
            slamPropagationPoseUsable &&
            (!localCoordinatesReset || preserveStitchedContinuity) &&
            (!slamPoseJumpDetected || preserveStitchedContinuity) &&
            stitchedPoseValid && stitchedPreviousLocalValid &&
            comparableSlamPose && localMapId == stitchedPreviousMapId &&
            stitchedPreviousFrameIndex + 1 == rgb.index;
        if (mapVioExclusive) {
            // This CSV field remains strictly in persistent-map coordinates.
            // A direct map match is a global pose observation; local VIO is
            // exported in its own sidecar and never converted through a map
            // bridge or used to fill a missing global pose.
            if (priorUsable && prior.T_camera_map.matrix().allFinite()) {
                selectedCameraFromMap = prior.T_camera_map;
                mapPoseValid = true;
                mapPoseTrusted = true;
                mapPoseProvisional = false;
                poseSource = "map_match";
            } else {
                ++noPoseCount;
            }
        } else if (priorUsable) {
            bool publishedOptimizedPose = false;
            // The tracker may accept the prior edge while the remaining
            // local-map observations pull the state away from the absolute
            // map measurement.  Do not expose that state blindly: only use
            // it when the same persistent-map observations were actually
            // optimized and their reprojection error did not get worse.
            const ORB_SLAM3::GlobalMapOptimizationStats& optimizationStats =
                slamSnapshot.global_map_optimization;
            const bool optimizedMapResidualUsable =
                globalPosePriorOptimizedThisFrame &&
                globalPosePriorAppliedThisFrame &&
                optimizationStats.observations > 0 &&
                std::isfinite(optimizationStats.reprojection_before_px) &&
                std::isfinite(optimizationStats.reprojection_after_px) &&
                optimizationStats.reprojection_after_px <=
                    std::max(optimizationStats.reprojection_before_px + 0.5,
                             optimizationStats.reprojection_before_px * 1.25);
            if ((fixedScaleImuBootstrap || options.publish_optimized_pose) &&
                globalPosePriorAcceptedThisFrame && slamSnapshot.valid &&
                slamSnapshot.pose_valid &&
                optimizedMapResidualUsable) {
                if ((atlasReferenceInstalled ||
                     (fixedScaleImuBootstrap && snapshotVisualMetricWorldInstalled)) &&
                    slamSnapshot.map == atlasReferenceMap &&
                    slamSnapshot.map_id == atlasReferenceMapId) {
                    selectedCameraFromMap = slamSnapshot.camera_from_local;
                    publishedOptimizedPose =
                        selectedCameraFromMap.matrix().allFinite();
                } else if (bridge.Stable() &&
                           bridge.MapFromLocal().matrix().allFinite()) {
                    selectedCameraFromMap =
                        bridge.ConvertCamera(slamSnapshot.camera_from_local);
                    publishedOptimizedPose =
                        selectedCameraFromMap.matrix().allFinite();
                }
            }
            if (!publishedOptimizedPose && !fixedScaleImuBootstrap) {
                selectedCameraFromMap = prior.T_camera_map;
            }
            mapPoseValid = (publishedOptimizedPose || !fixedScaleImuBootstrap) &&
                selectedCameraFromMap.matrix().allFinite();
            mapPoseTrusted = mapPoseValid;
            poseSource = fixedScaleImuBootstrap
                ? (publishedOptimizedPose ? "prior_joint_optimized" : "none")
                : (publishedOptimizedPose ? "prior_map_optimized" : "prior_map");
        } else {
            // After Atlas installation Tracking marks propagated poses as
            // belonging to the persistent world.  That marker only describes
            // the coordinate frame; it is not an absolute measurement.  If a
            // trusted map pose from the preceding frame is available, use the
            // relative SLAM motion from that anchor first.  Publishing the
            // raw persistent pose here lets long VIO drift accumulate from
            // the Atlas-install pose and can create a large jump when the
            // next PnP match arrives.
            const bool persistentSlamPoseInMap =
                slamSnapshot.valid && slamSnapshot.pose_valid &&
                slamSnapshot.persistent_map_pose_valid && currentLocalMap &&
                slamSnapshot.persistent_map_id == slamSnapshot.map_id &&
                slamSnapshot.camera_from_local.matrix().allFinite();
            if (persistentSlamPoseInMap && !canStitchLocal) {
                selectedCameraFromMap = slamSnapshot.camera_from_local;
                mapPoseValid = true;
                // Same coordinates do not imply a new absolute visual
                // observation.  Keep this drift-prone propagation separate
                // from directly matched poses in reports and replay.
                mapPoseProvisional = true;
                poseSource = "slam_persistent_map";
            }
        }
        if (!mapVioExclusive) {
        if (!mapPoseValid && preserveStitchedContinuity && stitchedPoseValid) {
            // The SLAM coordinate correction happened on this frame.  Do not
            // interpret the numeric pose change as physical motion; hold the
            // last persistent-frame pose and begin relative propagation on
            // the following frame.
            selectedCameraFromMap = stitchedCameraFromMap;
            mapPoseValid = selectedCameraFromMap.matrix().allFinite();
            mapPoseProvisional = mapPoseValid;
            poseSource = mapPoseValid ? "slam_local_stitched" : "none";
            if (mapPoseValid) ++localFallbackCount;
        } else if (!mapPoseValid && canStitchLocal) {
            // Once a frame has a persistent-map pose, keep the fallback
            // trajectory continuous by applying only the SLAM relative motion
            // from that frame.  Re-evaluating the bridge on every fallback
            // frame lets bridge drift move the whole trajectory.
            const Sophus::SE3f relativeCameraMotion =
                slamCameraFromLocal *
                stitchedPreviousCameraFromLocal.inverse();
            const Sophus::SE3f scaledRelativeCameraMotion(
                relativeCameraMotion.unit_quaternion(),
                stitchedLocalMotionScale *
                    relativeCameraMotion.translation());
            selectedCameraFromMap = scaledRelativeCameraMotion *
                stitchedCameraFromMap;
            mapPoseValid = selectedCameraFromMap.matrix().allFinite();
            if (mapPoseValid) {
                mapPoseProvisional = true;
                poseSource = "slam_local_stitched";
                ++localFallbackCount;
            }
        } else if (!mapPoseValid && bridgedSlamPoseInMap) {
            selectedCameraFromMap =
                bridge.ConvertCamera(slamCameraFromLocal);
            mapPoseValid = selectedCameraFromMap.matrix().allFinite();
            mapPoseTrusted = mapPoseValid;
            if (mapPoseValid) {
                poseSource = "slam_map_aligned";
                ++alignedFallbackCount;
            }
        } else if (!mapPoseValid && slamValid && slamMetricReady &&
                   bridge.CanPropagate()) {
            selectedCameraFromMap =
                bridge.ConvertCameraForPropagation(slamCameraFromLocal);
            mapPoseValid = selectedCameraFromMap.matrix().allFinite();
            if (mapPoseValid) {
                mapPoseProvisional = true;
                poseSource = "slam_fallback_aligned_provisional";
                ++provisionalAlignedFallbackCount;
            }
        } else if (!mapPoseValid && validatedSimilarityTrajectoryUsable) {
            mapPoseValid = bridge.TryConvertCameraForValidatedTrajectory(
                slamCameraFromLocal,
                options.anchor_max_propagation_gap_frames,
                &selectedCameraFromMap);
            if (mapPoseValid) {
                mapPoseProvisional = true;
                poseSource = "slam_similarity_validated_provisional";
                ++validatedSimilarityFallbackFrames;
            } else {
                ++noPoseCount;
            }
        } else if (!mapPoseValid && slamValid) {
            selectedCameraFromMap = slamCameraFromLocal;
            poseSource = "slam_local";
            ++localFallbackCount;
        } else if (!mapPoseValid) {
            ++noPoseCount;
        }
        }

        if (fixedScaleImuBootstrap && mapPoseValid &&
            poseSource != "prior_joint_optimized" &&
            poseSource != "map_vio_joint") {
            // An accepted independent PnP candidate does not turn an aligned
            // SLAM fallback into a new absolute optimized measurement. Keep
            // the final merger from using such rows as visual anchor facts.
            mapPoseTrusted = false;
            mapPoseProvisional = true;
        }

        if (!mapVioExclusive && !fixedScaleImuBootstrap &&
            options.pnp_window_size >= 2) {
            // The window is valid only while consecutive accepted prior poses
            // belong to the same local SLAM coordinate chain.  Clear it on
            // every gap/reset, including the DEGRADED and RELOCALIZING
            // states; otherwise old samples can constrain a new segment.
            const bool priorPoseForWindow = priorUsable && mapPoseValid &&
                (poseSource == "prior_map" ||
                 poseSource == "prior_map_optimized");
            const bool relativeUsable = priorPoseForWindow &&
                !localCoordinatesReset && !slamPoseJumpDetected && slamValid &&
                stitchedPreviousLocalValid && comparableSlamPose &&
                stitchedPreviousFrameIndex + 1 == rgb.index;
            if (!priorPoseForWindow || localCoordinatesReset ||
                slamPoseJumpDetected || !relativeUsable) {
                pnpWindow.Reset();
            }
            if (priorPoseForWindow) {
                Sophus::SE3f relativeMotion;
                if (relativeUsable) {
                    const Sophus::SE3f rawRelative = slamCameraFromLocal *
                        stitchedPreviousCameraFromLocal.inverse();
                    relativeMotion = Sophus::SE3f(
                        rawRelative.unit_quaternion(),
                        stitchedLocalMotionScale * rawRelative.translation());
                }
                // Always use the direct PnP result as the absolute factor.  If
                // tracker-refined publication is enabled, it is still only a
                // starting output; it must not become a second drifting
                // measurement in this window.
                Sophus::SE3f optimized;
                if (pnpWindow.Add(rgb.index, prior.T_camera_map,
                                  relativeMotion, relativeUsable,
                                  &optimized)) {
                    const float centerCorrection = static_cast<float>(
                        (optimized.inverse().translation() -
                         prior.T_camera_map.inverse().translation()).norm());
                    const float rotationCorrectionDeg = static_cast<float>(
                        (optimized.so3() * prior.T_camera_map.so3().inverse())
                            .log().norm() * 57.29577951308232);
                    if (std::isfinite(centerCorrection) &&
                        std::isfinite(rotationCorrectionDeg) &&
                        centerCorrection <=
                            options.pnp_window_max_translation_residual_m &&
                        rotationCorrectionDeg <=
                            options.pnp_window_max_rotation_residual_deg) {
                        selectedCameraFromMap = optimized;
                        mapPoseValid = selectedCameraFromMap.matrix().allFinite();
                        mapPoseTrusted = mapPoseValid;
                        mapPoseProvisional = false;
                        poseSource = "prior_map_window";
                    }
                }
            }
        }

        // Refresh the stitched trajectory anchor whenever a pose is already
        // expressed in the persistent map frame. A stitched local pose keeps
        // propagating from that anchor until SLAM changes local coordinates.
        const bool directGlobalPose = mapPoseValid &&
             (poseSource == "prior_map" ||
             poseSource == "prior_map_window" ||
             poseSource == "prior_map_optimized" ||
             poseSource == "prior_joint_optimized" ||
             poseSource == "slam_persistent_map" ||
             poseSource == "slam_map_aligned" ||
             poseSource == "slam_fallback_aligned" ||
             poseSource == "slam_fallback_aligned_provisional" ||
             poseSource == "slam_similarity_validated_provisional" ||
             poseSource == "map_vio_joint");
        if (localCoordinatesReset) {
            // A reset, BA coordinate revision, or detected jump invalidates
            // every relative-motion chain from the old SLAM coordinates. A
            // simultaneous PnP/aligned pose may seed the new generation, but
            // otherwise the trajectory must remain unresolved until another
            // global observation arrives.
            if (!preserveStitchedContinuity) {
                stitchedPreviousLocalValid = false;
                stitchedPoseValid = false;
                stitchedLocalMotionScale = 1.0f;
            } else {
                // Keep the previous global anchor, but restart the local
                // relative-motion chain at the post-optimization pose.
                stitchedPreviousCameraFromLocal = slamCameraFromLocal;
                stitchedPreviousLocalValid = true;
                stitchedPreviousMapId = localMapId;
                stitchedPreviousFrameIndex = rgb.index;
            }
            if (directGlobalPose) {
                stitchedCameraFromMap = selectedCameraFromMap;
                stitchedPoseValid = true;
            }
        } else if (mapPoseValid) {
            stitchedCameraFromMap = selectedCameraFromMap;
            stitchedPoseValid = true;
        }
        if ((priorUsable ||
             poseSource == "slam_similarity_validated_provisional") &&
            mapPoseValid && bridge.ScaleValidated() &&
            std::isfinite(bridge.MapFromLocalScale()) &&
            bridge.MapFromLocalScale() > 0.0f) {
            stitchedLocalMotionScale = bridge.MapFromLocalScale();
        }
        // Keep a local anchor for both OK and RECENTLY_LOST frames.  This is
        // only a trajectory-output aid; update eligibility below continues
        // to require `slamValid`, metric readiness, and a stable bridge.
        if (slamPropagationPoseUsable && currentLocalMap &&
            (!localCoordinatesReset || preserveStitchedContinuity ||
             directGlobalPose)) {
            stitchedPreviousCameraFromLocal = slamCameraFromLocal;
            stitchedPreviousLocalValid = true;
            stitchedPreviousMapId = localMapId;
            stitchedPreviousFrameIndex = rgb.index;
        } else {
            stitchedPreviousLocalValid = false;
            stitchedPreviousMapId =
                std::numeric_limits<unsigned long>::max();
            stitchedPreviousFrameIndex = -1;
        }

        if (finalizedBridgeReplayEnabled) {
            deferredFrame.mode = modeName;
            deferredFrame.pose_source = poseSource;
            deferredFrame.prior_accepted = priorUsable;
            deferredFrame.selected_map_pose_valid = mapPoseValid;
            if (mapPoseValid) {
                deferredFrame.selected_camera_from_map =
                    selectedCameraFromMap;
            }
            deferredFrame.trusted_map_pose = mapPoseValid && mapPoseTrusted;
            if (deferredFrame.trusted_map_pose) {
                deferredFrame.trusted_camera_from_map = selectedCameraFromMap;
            }
            deferredFrame.persistent_reference_invalidated =
                atlasCoordinateFrameInvalidated;
            deferredFrame.closed_gap_candidate =
                poseSource == "slam_local_stitched" && slamValid &&
                slamMetricReady &&
                (!localCoordinatesReset || preserveStitchedContinuity) &&
                (!slamPoseJumpDetected || preserveStitchedContinuity) &&
                !atlasCoordinateFrameInvalidated && mapPoseValid;
            if (deferredFrame.closed_gap_candidate) {
                deferredFrame.has_provisional_camera_from_map = true;
                deferredFrame.provisional_camera_from_map =
                    selectedCameraFromMap;
            }
        }

        ORB_SLAM3::ExplorationSubmapFrame explorationFrame;
        const bool recordExplorationSubmap = finalizedObservationCapture;
        if (recordExplorationSubmap) {
            explorationFrame.frame_index = rgb.index;
            explorationFrame.timestamp = timestamp;
            explorationFrame.map_id = localMapId;
            explorationFrame.coordinate_revision = localCoordinateRevision;
            explorationFrame.visual_recovery_epoch = visualRecoveryEpoch;
            explorationFrame.bridge_generation = independentCoordinateMode
                ? 0 : bridge.Generation();
            // A large correction caused by an accepted absolute prior is a
            // discontinuity in the published map pose, but it does not break
            // the archived SLAM coordinate frame: the local camera pose and
            // its feature geometry remain in the same Atlas generation.  Do
            // not turn that hand-off into a hard retroactive segment cut;
            // doing so strands the long local interval on a single prior
            // anchor.  Only an autonomous SLAM jump marks a local boundary.
            explorationFrame.pose_jump_reset = slamPoseJumpBoundary;
            explorationFrame.pose_valid = slamPropagationPoseUsable;
            explorationFrame.metric_ready = slamMetricReady;
            explorationFrame.bridge_stable = effectiveBridgeStable;
            if (slamPropagationPoseUsable) {
                explorationFrame.camera_from_local = slamCameraFromLocal;
            }
            if (!independentCoordinateMode &&
                effectiveMapFromLocal.matrix().allFinite()) {
                explorationFrame.map_from_local = effectiveMapFromLocal;
                explorationFrame.map_from_local_scale =
                    std::isfinite(effectiveBridgeScale) &&
                            effectiveBridgeScale > 0.0f
                        ? effectiveBridgeScale : 1.0f;
            }
            explorationFrame.velocity = slamSnapshot.velocity;
            explorationFrame.velocity_valid = slamSnapshot.velocity_valid;
            explorationFrame.imu_bias = slamSnapshot.imu_bias;
            explorationFrame.imu_bias_valid = slamSnapshot.imu_bias_valid;
            explorationFrame.imu_samples.assign(
                imuMeasurements.begin(), imuMeasurements.end());
            CollectExplorationFeatures(slamSnapshot,
                                       &explorationFrame.features);
            // Retain feature identities, not an absolute map-to-local pose.
            // Prepared image features are shared by PnP and Tracker, so the
            // query index addresses the same local landmark snapshot.
            if (postScanOnlyMapUpdateMode && priorUsable &&
                priorReferenceSupportSufficient && slamValid &&
                SelectLifecycleEvidenceMap(priorSelection.source) == primaryUpdateMap) {
                auto& matches = postScanCorrespondencesByMap[localMapId];
                ORB_SLAM3::PostScanTrustedValidation::TrustedView trustedView;
                trustedView.camera_from_map = prior.T_camera_map;
                trustedView.source_id = lifecycleSourceId;
                trustedView.frame_index = rgb.index;
                trustedView.timestamp = timestamp;
                std::unordered_set<int> trustedReferenceIds;
                for (const auto& observation : prior.map_observations) {
                    if (observation.feature_index < 0 ||
                        static_cast<std::size_t>(observation.feature_index) >= primaryUpdateMap->Size()) continue;
                    const auto id = static_cast<std::size_t>(observation.feature_index);
                    if (id < trustedReferenceBoundary || primaryUpdateMap->Features()[id].globally_verified)
                        trustedReferenceIds.insert(observation.feature_index);
                }
                trustedView.verified_reference_landmarks = trustedReferenceIds.size();
                postScanTrustedViewsByMap[localMapId].push_back(trustedView);
                for (const auto& observation : prior.map_observations) {
                    if (!observation.IsFinite() || observation.query_feature_index < 0 || observation.feature_index < 0 ||
                        static_cast<std::size_t>(observation.query_feature_index) >=
                            slamSnapshot.keypoints.size() ||
                        static_cast<std::size_t>(observation.query_feature_index) >=
                            slamSnapshot.landmarks.size() ||
                        static_cast<std::size_t>(observation.feature_index) >= primaryUpdateMap->Size()) continue;
                    const auto queryIndex = static_cast<std::size_t>(observation.query_feature_index);
                    const auto& keypoint = slamSnapshot.keypoints[queryIndex];
                    const Eigen::Vector2f idealPixel(keypoint.pt.x, keypoint.pt.y);
                    const auto& landmark = slamSnapshot.landmarks[queryIndex];
                    if (!idealPixel.allFinite() || (idealPixel - observation.pixel).norm() > 0.5f ||
                        !landmark.present || !landmark.valid || !landmark.position.allFinite() ||
                        landmark.id == ORB_SLAM3::kInvalidVisualTrackId) continue;
                    ORB_SLAM3::PostScanMapAlignmentAdapter::LandmarkCorrespondence match;
                    match.local_track_id = landmark.id;
                    match.prior_feature_index = static_cast<std::size_t>(observation.feature_index);
                    match.frame_index = rgb.index;
                    match.map_id = localMapId;
                    match.coordinate_revision = explorationFrame.coordinate_revision;
                    match.capture_coordinate_revision = explorationFrame.coordinate_revision;
                    match.recovery_epoch = explorationFrame.visual_recovery_epoch;
                    match.query_feature_index = observation.query_feature_index;
                    match.pixel_x = idealPixel.x();
                    match.pixel_y = idealPixel.y();
                    match.octave = keypoint.octave;
                    match.inverse_sigma2 = std::pow(runtime.orb_scale_factor,
                        -2.0f * std::max(0, keypoint.octave));
                    match.pnp_inlier_ratio = prior.inlier_ratio;
                    match.pnp_spatial_coverage = prior.spatial_coverage;
                    const Eigen::Vector3f cameraPoint = prior.T_camera_map * observation.world_point;
                    if (cameraPoint.allFinite() && cameraPoint.z() > 0.0f) {
                        const Eigen::Vector2f projected(
                            runtime.camera.fx * cameraPoint.x() / cameraPoint.z() + runtime.camera.cx,
                            runtime.camera.fy * cameraPoint.y() / cameraPoint.z() + runtime.camera.cy);
                        match.pnp_reprojection_error_px = (projected - idealPixel).norm();
                    }
                    if (queryIndex < static_cast<std::size_t>(slamSnapshot.descriptors.rows)) {
                        const cv::Mat queryDescriptor = slamSnapshot.descriptors.row(static_cast<int>(queryIndex));
                        const auto& reference = primaryUpdateMap->Features()[match.prior_feature_index];
                        float distance = 257.0f;
                        const auto considerDescriptor = [&](const cv::Mat& descriptor) {
                            if (!descriptor.empty() && descriptor.type() == CV_8U && descriptor.total() == 32)
                                distance = std::min(distance, static_cast<float>(cv::norm(
                                    queryDescriptor, descriptor.reshape(1, 1), cv::NORM_HAMMING)));
                        };
                        considerDescriptor(reference.descriptor);
                        for (const auto& descriptor : reference.descriptors) considerDescriptor(descriptor);
                        if (distance <= 256.0f) match.descriptor_distance = distance;
                    }
                    matches.push_back(std::move(match));
                }
            }
            if (priorUsable && prior.T_camera_map.matrix().allFinite()) {
                explorationFrame.has_anchor = true;
                explorationFrame.prior_camera_from_map = prior.T_camera_map;
                explorationFrame.anchor_inliers = prior.inliers;
                explorationFrame.anchor_reprojection_rmse_px =
                    prior.reprojection_rmse;
            }
        }

        bool updateEligibleThisFrame = !independentCoordinateMode &&
            fixedScaleUpdateReady && backendSynchronized &&
            !priorRejectedBySlamConsistency &&
            UpdateAllowedAfterCoordinateReset(
            localCoordinatesReset, UpdateEligibleThisFrame(
            queryUpdateEnabled,
            mode == ORB_SLAM3::VisualLocalizationState::SLAM_FALLBACK ||
                options.session_continuous_observations ||
                (referenceFirstUpdateEnabled && priorUsable &&
                 priorSelection.source ==
                     ORB_SLAM3::VisualLocalizationSelectionSource::FALLBACK),
            slamValid, finalizedBridgeReplayEnabled, slamMetricReady,
            effectiveBridgeStable));
        // An appended-dominated PnP pose remains useful for the current
        // trajectory and bridge, but it is not reliable enough to create the
        // next generation of persistent landmarks.  Keep this separate from
        // prior.accepted so rejecting an update does not force a SLAM fallback.
        const bool referenceSupportSufficient =
            priorReferenceSupportSufficient;
        if (priorUsable && !referenceSupportSufficient) {
            ++referenceSupportUpdateRejectedCount;
        }
        bool mapUpdateEligible = !independentCoordinateMode &&
            backendSynchronized &&
            PermanentMapUpdateEligible(
                updateEligibleThisFrame && referenceSupportSufficient,
                effectiveBridgeStable);
        if (mapUpdateEligible) {
            if (fixedScaleImuBootstrap)
                fixedScaleAuditedFrames.insert(rgb.index);
            if (!ApplyPersistentFrameEvidence()) return false;
        }
        if (recordExplorationSubmap) {
            explorationFrame.map_update_eligible = mapUpdateEligible;
        }
        if (finalizedBridgeReplayEnabled) {
            // Cache only frames that are already eligible under the same
            // strict bridge condition used by the online update path.  A
            // provisional pose may be useful for continuous output, but its
            // observations must never become update-eligible merely because
            // the later replay happens to recover a stable bridge.
            deferredFrame.update_eligible = mapUpdateEligible;
            if (localCoordinatesReset) deferredFrame.update_eligible = false;
        }
        const std::size_t storedForCapacity = finalizedBridgeReplayEnabled
            ? deferredObservationCount : sessionSubmaps.StoredObservationCount();
        // The finalized replay must cache observations only when the frame
        // already satisfies the strict permanent-map update gate.  In
        // particular, a metric-ready SLAM pose converted with a provisional
        // propagation transform may be useful for trajectory output, but it
        // must not consume the deferred-observation budget or enter replay.
        const bool closedGapObservationFrame = finalizedBridgeReplayEnabled &&
            fixedScaleUpdateReady && deferredFrame.closed_gap_candidate &&
            (!fixedScaleImuBootstrap || mapUpdateEligible) &&
            !priorRejectedBySlamConsistency;
        const bool collectUpdateObservations =
            (!independentCoordinateMode &&
             ShouldCollectUpdateObservations(
                 finalizedBridgeReplayEnabled, updateEligibleThisFrame,
                 mapUpdateEligible)) || closedGapObservationFrame;
        ORB_SLAM3::LocalVisualFeatureObservationVector
            explorationFrameObservations;
        if (recordExplorationSubmap && slamSnapshot.valid &&
            slamPropagationPoseUsable) {
            CollectFallbackObservationsLocal(
                slamSnapshot, slamCameraFromLocal, runtime,
                landmarkGeometryConfig, depthMeters, rgb.index, timestamp,
                lifecycleSourceId,
                independentCoordinateMode
                    ? (relativeAnchorValid
                           ? static_cast<int>(rgb.index - relativeAnchorFrameId)
                           : -1)
                    : bridge.FramesSinceAnchor(),
                (!independentCoordinateMode && priorUsable)
                    ? &prior.T_camera_map : nullptr,
                maximumObservationsPerFrame, &explorationFrameObservations,
                nullptr);
            explorationFrame.observations = explorationFrameObservations;
        }
        if (!independentCoordinateMode && collectUpdateObservations &&
            storedForCapacity < options.maximum_update_observations) {
            const std::size_t remaining = options.maximum_update_observations -
                storedForCapacity;
            ORB_SLAM3::LocalVisualFeatureObservationVector frameObservations;
            ORB_SLAM3::VisualLandmarkGeometryReport frameGeometryReport;
            CollectFallbackObservationsLocal(
                slamSnapshot, slamCameraFromLocal, runtime,
                landmarkGeometryConfig, depthMeters, rgb.index, timestamp,
                lifecycleSourceId, bridge.FramesSinceAnchor(),
                priorUsable ? &prior.T_camera_map : nullptr,
                std::min(maximumObservationsPerFrame, remaining),
                &frameObservations, &frameGeometryReport);
            AccumulateLandmarkGeometryReport(
                frameGeometryReport, &fallbackGeometryTotals);
            if (finalizedBridgeReplayEnabled) {
                deferredObservationCount += frameObservations.size();
                deferredFrame.observations = std::move(frameObservations);
            } else {
                sessionSubmaps.AddLocalObservations(frameObservations);
                if (alternateSessionSubmaps) {
                    alternateSessionSubmaps->AddLocalObservations(
                        frameObservations);
                }
            }
        }

        // Coordinate-dependent persistent mutations are complete. Release the
        // SLAM map before allocations and report I/O that do not use it.
        if (snapshotMapLock.owns_lock()) snapshotMapLock.unlock();
        if (recordExplorationSubmap) {
            std::string explorationError;
            if (!explorationSubmap.AddFrame(std::move(explorationFrame),
                                            &explorationError)) {
                std::cerr << "[visual-localization] exploration submap frame "
                             "rejected: " << explorationError << std::endl;
            }
        }
        if (finalizedBridgeReplayEnabled) {
            deferredUpdateFrames.push_back(std::move(deferredFrame));
        }

        // Keep the raw jump value for diagnostics, but only the first frame
        // of a consecutive run is a hard boundary for the next iteration.
        previousSlamPoseJumpDetected = slamPoseJumpDetected;

        if (localizationAbReport.is_open()) {
            WriteLocalizationAbRow(
                localizationAbReport, rgb.index, timestamp, "control",
                "control", featureMapPath, featureMap.Size(), referencePrior,
                referenceLocalizationTimeMs);
            if (fallbackAttempted) {
                WriteLocalizationAbRow(
                    localizationAbReport, rgb.index, timestamp,
                    localizationFallbackArm.spec.label, "active_fallback",
                    localizationFallbackArm.spec.feature_map_path,
                    localizationFallbackArm.feature_map->Size(), fallbackPrior,
                    featureExtractionTimeMs + fallbackLocalizationTimeMs);
            }
            for (std::size_t armIndex = 0;
                 armIndex < localizationAbArms.size(); ++armIndex) {
                WriteLocalizationAbRow(
                    localizationAbReport, rgb.index, timestamp,
                    localizationAbArms[armIndex].spec.label, "candidate",
                    localizationAbArms[armIndex].spec.feature_map_path,
                    localizationAbArms[armIndex].feature_map->Size(),
                    localizationAbResults[armIndex],
                    featureExtractionTimeMs +
                        localizationAbTimesMs[armIndex]);
            }
        }
        if (pnpMatchReport.is_open()) {
            WritePnPMatchRows(
                pnpMatchReport, rgb.index, "control", referencePrior);
            WritePnPPoseRow(pnpPoseReport,rgb.index,timestamp,"control",priorMapLabel,
                priorSelection.source == ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE,
                priorUsable,slamSnapshot,referencePrior);
            if (fallbackAttempted) {
                WritePnPMatchRows(
                    pnpMatchReport, rgb.index,
                    localizationFallbackArm.spec.label, fallbackPrior);
                WritePnPPoseRow(pnpPoseReport,rgb.index,timestamp,
                    localizationFallbackArm.spec.label,priorMapLabel,
                    priorSelection.source == ORB_SLAM3::VisualLocalizationSelectionSource::FALLBACK,
                    priorUsable,slamSnapshot,fallbackPrior);
            }
            for (std::size_t armIndex = 0;
                 armIndex < localizationAbArms.size(); ++armIndex) {
                WritePnPMatchRows(
                    pnpMatchReport, rgb.index,
                    localizationAbArms[armIndex].spec.label,
                    localizationAbResults[armIndex]);
                WritePnPPoseRow(pnpPoseReport,rgb.index,timestamp,
                    localizationAbArms[armIndex].spec.label,priorMapLabel,false,false,
                    slamSnapshot,localizationAbResults[armIndex]);
            }
            if (!pnpMatchReport.good() || !pnpPoseReport.good()) {
                std::cerr << "[visual-localization] failed writing PnP reports at frame "
                          << rgb.index << std::endl;
                return false;
            }
        }

        report << rgb.index << "," << std::setprecision(9) << timestamp
               << "," << modeName << "," << poseSource << ","
               << priorMapLabel << "," << priorDiagnosticMapLabel
               << "," << (fallbackAttempted ? 1 : 0)
               << "," << (referencePrior.accepted ? 1 : 0)
               << "," << CsvSafe(referencePrior.rejection_reason)
               << "," << (fallbackAttempted && fallbackPrior.solved ? 1 : 0)
               << ","
               << (fallbackAttempted && fallbackPrior.accepted ? 1 : 0)
               << ","
               << (fallbackAttempted
                       ? CsvSafe(fallbackPrior.rejection_reason)
                       : "not_attempted")
               << "," << fallbackLocalizationTimeMs
               << "," << slamState << "," << (slamMetricReady ? 1 : 0)
               << "," << (slamImuInitialized ? 1 : 0)
               << "," << (slamImuBa1 ? 1 : 0)
               << "," << (slamImuBa2 ? 1 : 0) << ",";
        if (currentLocalMap) report << localMapId;
        else report << -1;
        report << "," << localCoordinateRevision
               << "," << (slamRecoveryEvent ? 1 : 0)
               << "," << visualRecoveryEpoch
               << "," << (slamPoseJumpDetected ? 1 : 0) << ",";
        if (std::isfinite(slamTranslationStepM)) {
            report << slamTranslationStepM;
        } else {
            report << "nan";
        }
        report << ",";
        if (std::isfinite(slamRotationStepDeg)) {
            report << slamRotationStepDeg;
        } else {
            report << "nan";
        }
        report << "," << (localCoordinatesReset ? 1 : 0)
               << "," << CsvSafe(bridgeResetReason)
               << "," << (atlasReferenceInstalled ? 1 : 0)
               << "," << (atlasCoordinateFrameInvalidated ? 1 : 0)
               << "," << (localCoordinatesReset ? 1 : 0)
               << "," << (coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::MAP_CHANGED)
                                  ? 1 : 0)
               << "," << ((coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::MAP_CHANGED) ||
                            coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED))
                                  ? 1 : 0)
               << "," << (coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED)
                                  ? 1 : 0)
               << "," << (coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED)
                                  ? 1 : 0)
               << "," << (coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::VISUAL_RECOVERY)
                                  ? 1 : 0)
               << "," << (coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::POSE_JUMP)
                                  ? 1 : 0)
               << "," << ((coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::SNAPSHOT_MISSING) ||
                            coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::SNAPSHOT_INVALIDATED))
                                  ? 1 : 0)
               << "," << (coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::METRIC_SCALE_LOST)
                                  ? 1 : 0)
               << "," << (coordinateReset.Observed(
                                  ORB_SLAM3::SlamCoordinateResetCause::IMU_BA2_COMPLETED)
                                  ? 1 : 0)
               << "," << (installedAtlasReferenceInvalidated ? 1 : 0)
               << "," << prior.feature_count << ","
               << prior.descriptor_matches << ","
               << (prior.relaxed_reverse_ratio_attempted ? 1 : 0) << ","
               << (prior.relaxed_reverse_ratio_used ? 1 : 0) << ","
               << prior.relaxed_reverse_ratio_descriptor_matches << ","
               << prior.relaxed_reverse_ratio_inliers << ","
               << (prior.relaxed_reverse_ratio_solved ? 1 : 0) << ","
               << prior.relaxed_reverse_ratio_inlier_ratio << ","
               << prior.relaxed_reverse_ratio_reprojection_rmse << ","
               << prior.relaxed_reverse_ratio_spatial_coverage << ","
               << prior.relaxed_reverse_ratio_positive_depth_ratio << ","
               << prior.relaxed_reverse_ratio_image_grid_cells << ","
               << CsvSafe(prior.relaxed_reverse_ratio_rejection_reason) << ","
               << prior.inliers << ","
               << prior.inlier_ratio << "," << prior.reprojection_rmse << ","
               << prior.spatial_coverage << "," << prior.positive_depth_ratio
               << "," << prior.image_grid_cells
               << "," << (prior.pose_information_valid ? 1 : 0)
               << "," << prior.pose_translation_sigma_m
               << "," << prior.pose_rotation_sigma_rad
               << "," << (prior.projection_tracking_attempted ? 1 : 0)
               << "," << (prior.projection_tracking_used ? 1 : 0)
               << "," << (temporalTrackingAttemptedThisFrame ? 1 : 0)
               << "," << (prior.temporal_tracking_used ? 1 : 0)
               << "," << temporalAssociationsThisFrame
               << "," << prior.projected_landmarks
               << "," << prior.projection_matches
               << "," << (prior.projection_pose_jump_rejected ? 1 : 0)
               << "," << prior.projection_translation_correction_m
               << "," << prior.projection_rotation_correction_deg
               << "," << prior.depth_samples << ","
               << prior.depth_inlier_ratio << "," << (priorUsable ? 1 : 0)
               << "," << CsvSafe(priorApplicationRejectionReason) << ","
               << (mapPoseValid ? 1 : 0);
        WritePose(report, selectedCameraFromMap, mapPoseValid);
        report << "," << (mapPoseTrusted ? 1 : 0)
               << "," << (mapPoseProvisional ? 1 : 0)
               << "," << (mapVioPoseValid ? 1 : 0);
        const Sophus::SE3f cameraFromOdomForReport = mapVioPoseValid
            ? mapVioResult.camera_from_odom.cast<float>()
            : Sophus::SE3f();
        WritePose(report, cameraFromOdomForReport, mapVioPoseValid);
        report << "," << (mapVioPoseValid &&
                             mapVioResult.map_anchor_accepted ? 1 : 0)
               << "," << (mapVioPoseValid
                             ? mapVioResult.map_relative_factors : 0)
               << "," << (mapVioPoseValid
                             ? mapVioResult.map_relative_rmse_m
                             : std::numeric_limits<double>::quiet_NaN())
               << "," << (mapVioPoseValid && mapVioResult.map_alignment_valid ? 1 : 0)
               << "," << (mapVioPoseValid ? mapVioResult.map_reprojection_factors : 0)
               << "," << (mapVioPoseValid ? mapVioResult.rejected_map_reprojections : 0)
               << "," << (mapVioPoseValid ? mapVioResult.current_map_reprojection_inliers : 0)
               << "," << (mapVioPoseValid ? mapVioResult.map_reprojection_rmse_px
                             : std::numeric_limits<double>::quiet_NaN())
               << "," << (mapVioPoseValid && mapVioResult.optimization_fallback ? 1 : 0)
               << "," << (mapVioPoseValid ? mapVioResult.optimization_step_scale
                             : std::numeric_limits<double>::quiet_NaN())
               << "," << (mapVioPoseValid && mapVioResult.startup_control_active ? 1 : 0)
               << "," << (mapVioPoseValid && mapVioResult.startup_step_limited ? 1 : 0)
               << "," << (mapVioPoseValid ? mapVioResult.startup_multiview_landmarks : 0)
               << "," << (mapVioPoseValid ? mapVioResult.startup_translation_limit_m : 0.0)
               << "," << (mapVioPoseValid ? mapVioResult.startup_rotation_limit_rad : 0.0)
               << "," << (mapVioPoseValid ? mapVioResult.initial_cost
                             : std::numeric_limits<double>::quiet_NaN())
               << "," << (mapVioPoseValid ? mapVioResult.final_cost
                             : std::numeric_limits<double>::quiet_NaN())
               << "," << (mapVioPoseValid ? mapVioResult.local_visual_factors : 0)
               << "," << (mapVioPoseValid ? mapVioResult.unobservable_local_landmarks : 0)
               << "," << (mapVioPoseValid ? mapVioResult.recycled_single_view_landmarks : 0)
               << "," << (mapVioPoseValid ? mapVioResult.budget_rejected_local_observations : 0)
               << "," << (mapVioPoseValid ? mapVioResult.skipped_retirement_multiview_landmarks : 0)
               << "," << (mapVioPoseValid ? mapVioResult.prior_dimension : 0)
               << "," << (mapVioPoseValid ? mapVioResult.prior_measurements : 0)
               << "," << (mapVioPoseValid ? mapVioResult.retired_multiview_landmarks : 0)
               << "," << (mapVioPoseValid ? mapVioResult.reopened_multiview_landmarks : 0)
               << "," << (mapVioPoseValid ? mapVioResult.retired_multiview_pixels : 0)
               << "," << (mapVioPoseValid ? mapVioResult.excluded_retired_multiview_pixels : 0)
               << "," << (mapVioPoseValid ? mapVioResult.deferred_reopen_local_observations : 0)
               << "," << (mapVioPoseValid ? mapVioResult.track_prior_factors : 0)
               << "," << (mapVioPoseValid ? mapVioResult.track_prior_measurements : 0)
               << "," << (mapVioPoseValid ? mapVioResult.final_reclassified_local_observations : 0)
               << "," << (mapVioPoseValid ? mapVioResult.final_reclassification_passes : 0)
               << "," << (globalPosePriorQueuedThisFrame ? 1 : 0)
               << "," << (globalPosePriorConsumedThisFrame ? 1 : 0)
               << "," << (globalPosePriorAcceptedThisFrame ? 1 : 0)
               << "," << (globalPosePriorOptimizedThisFrame ? 1 : 0)
               << "," << (globalPosePriorAppliedThisFrame ? 1 : 0)
               << "," << (relativeConstraintQueuedThisFrame ? 1 : 0)
               << "," << (relativeConstraintConsumedThisFrame ? 1 : 0)
               << "," << (relativeConstraintAcceptedThisFrame ? 1 : 0)
               << "," << (relativeConstraintOptimizedThisFrame ? 1 : 0)
               << "," << (relativeConstraintAppliedThisFrame ? 1 : 0)
               << "," << slamSnapshot.relative_map_constraint_translation_residual_before_m
               << "," << slamSnapshot.relative_map_constraint_translation_residual_after_m
               << "," << slamSnapshot.relative_map_constraint_rotation_residual_before_rad
               << "," << slamSnapshot.relative_map_constraint_rotation_residual_after_rad
               << "," << (relativeConstraintRecoveryAttemptedThisFrame ? 1 : 0)
               << "," << (relativeConstraintRecoveryAppliedThisFrame ? 1 : 0)
               << "," << slamSnapshot.relative_map_constraint_previous_frame_id
               << "," << slamSnapshot.relative_map_constraint_current_frame_id
               << "," << (globalPosePriorDeltaTestedThisFrame ? 1 : 0)
               << "," << (globalPosePriorDeltaWithinLimitThisFrame ? 1 : 0)
               << "," << globalPosePriorTranslationDeltaM
               << "," << globalPosePriorRotationDeltaDeg
               << "," << (priorRejectedBySlamConsistency ? 1 : 0)
               << "," << (globalPosePriorAppliedThisFrame ? 1 : 0)
               << "," << (mapUpdateEligible ? 1 : 0)
               << "," << ORB_SLAM3::GlobalAnchorStateName(bridge.State())
               << "," << (bridge.Valid() ? 1 : 0)
               << "," << (bridge.Stable() ? 1 : 0)
               << "," << (bridge.CanPropagate() ? 1 : 0)
               << "," << bridge.FramesSinceAnchor()
               << "," << bridge.FramesSincePropagationAnchor()
               << "," << (bridgeUpdate.accepted ? 1 : 0)
               << "," << (bridgeUpdate.rejected ? 1 : 0)
               << "," << CsvSafe(bridgeUpdate.rejection_reason)
               << "," << bridge.Generation()
               << "," << bridge.WindowSize()
               << "," << bridge.TranslationRmseM()
               << "," << bridge.RotationRmseDeg()
               << "," << (bridge.ScaleObservable() ? 1 : 0)
               << "," << (bridge.ScaleValidated() ? 1 : 0)
               << "," << bridge.EstimatedScale()
               << "," << bridge.ScaleMad()
               << "," << bridge.ScalePairCount()
               << "," << bridge.ScaleWindowSize()
               << "," << bridge.LocalTrajectorySpanM()
               << "," << bridge.PriorTrajectorySpanM()
               << "," << (validatedSimilarityTrajectoryUsable ? 1 : 0)
               << "," << bridge.SimilarityScale()
               << "," << bridge.SimilarityRmseM()
               << "," << stitchedLocalMotionScale;
        report << "," << (retrievalRequested ? 1 : 0)
               << "," << prior.retrieval_candidates
               << "," << prior.retrieval_voted_features
               << "," << prior.retrieval_best_score
               << "," << (prior.retrieval_fallback_exhaustive ? 1 : 0);
        report << "," << (prior.keyframe_retrieval_attempted ? 1 : 0)
               << "," << prior.keyframe_retrieval_candidates
               << "," << prior.keyframe_retrieval_voted_descriptors
               << "," << prior.keyframe_retrieval_selected_keyframes
               << "," << prior.keyframe_retrieval_best_score
               << "," << (prior.keyframe_retrieval_fallback_landmark ? 1 : 0);
        report << "," << prior.keyframe_retrieval_query_descriptors
               << "," << (prior.keyframe_coarse_index_attempted ? 1 : 0)
               << "," << (prior.keyframe_coarse_index_used ? 1 : 0)
               << "," << prior.keyframe_coarse_index_candidate_rows
               << "," << prior.keyframe_appended_landmarks_considered
               << "," << prior.keyframe_appended_landmarks_voted
               << "," << prior.keyframe_appended_landmarks_selected
               << "," << prior.keyframe_route_records_considered
               << "," << prior.keyframe_route_records_with_votes
               << "," << prior.keyframe_route_records_selected
               << ","
               << prior.keyframe_appended_landmarks_keyframe_proposed
               << "," << prior.keyframe_appended_landmarks_direct_proposed
               << ","
               << (prior.appended_landmark_boundary_known ? 1 : 0)
               << "," << prior.indexed_feature_count
               << "," << prior.appended_landmark_matches
               << "," << prior.appended_landmark_inliers
               << "," << prior.reference_landmark_inliers
               << "," << prior.appended_landmark_inlier_ratio;
        const double queryTimeMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - frameStartTime).count();
        ORB_SLAM3::MapVioBackend::Result onlineRuntimeResult;
        const bool onlineRuntimeCurrent = onlineMapVioEnabled &&
            slam.GetOnlineMapVioSnapshot(&onlineRuntimeResult, false) &&
            std::abs(onlineRuntimeResult.state.timestamp - timestamp) < 1e-5;
        report << "," << queryTimeMs
               << "," << priorLocalizationTimeMs
               << "," << slamTrackingTimeMs
               << "," << (globalRetrievalRunThisFrame ? 1 : 0)
               << "," << (globalRetrievalScheduledThisFrame ? 1 : 0)
               << "," << (onlineRuntimeCurrent && onlineRuntimeResult.optimization_performed ? 1 : 0)
               << "," << (onlineRuntimeCurrent ? onlineRuntimeResult.pending_frames : 0)
               << "," << (onlineRuntimeCurrent ? onlineRuntimeResult.solve_time_ms : 0.0)
               << "," << (onlineRuntimeCurrent ? onlineRuntimeResult.graph_update_time_ms : 0.0)
               << "," << (onlineRuntimeCurrent ? onlineRuntimeResult.graph_reused_vertices : 0)
               << "," << (onlineRuntimeCurrent ? onlineRuntimeResult.graph_reused_factors : 0)
               << "," << (options.deterministic_step
                                ? (backendSynchronized ? 1 : 0) : -1)
               << "," << (options.deterministic_step
                                ? (backendLocalMappingIdle ? 1 : 0) : -1)
               << "," << (options.deterministic_step
                                ? (backendLoopClosingIdle ? 1 : 0) : -1)
               << "," << backendWaitMs
               << "," << (options.deterministic_step
                                ? backendRemainingKeyframes : -1)
               << "," << (options.deterministic_step
                                ? backendRemainingLoopKeyframes : -1)
               << "," << lifecycleFrame.input_evidence
               << "," << lifecycleFrame.visible_evidence
               << "," << lifecycleFrame.matched_evidence
               << "," << lifecycleFrame.ignored_unobserved
               << "," << lifecycleFrame.temporally_suppressed
               << "," << lifecycleFrame.viewpoint_checked
               << "," << lifecycleFrame.viewpoint_compatible
               << "," << lifecycleFrame.viewpoint_suppressed
               << "," << lifecycleFrame.viewpoint_unknown
               << "," << lifecycleFrame.invalid_evidence
               << "," << lifecycleFrame.became_uncertain
               << "," << lifecycleFrame.became_obsolete
               << "," << lifecycleFrame.reactivated
               << "," << lifecycleFrame.newly_verified
               << "," << (lifecycleViewpointAbMap ? 1 : 0)
               << "," << lifecycleViewpointAbFrame.viewpoint_suppressed
               << "," << lifecycleViewpointAbFrame.became_uncertain
               << "," << lifecycleViewpointAbFrame.became_obsolete
               << "," << lifecycleViewpointAbFrame.reactivated
               << "," << lifecycleViewpointAbFrame.newly_verified;
        const ORB_SLAM3::GlobalMapOptimizationStats& optimizationStats =
            slamSnapshot.global_map_optimization;
        report << "," << optimizationStats.path
               << "," << optimizationStats.observations
               << "," << optimizationStats.duplicate_slam_observations
               << "," << optimizationStats.reprojection_before_px
               << "," << optimizationStats.reprojection_after_px
               << "," << optimizationStats.translation_delta_m
               << "," << optimizationStats.rotation_delta_rad;
        report << "," << (prior.keyframe_hypotheses_attempted ? 1 : 0)
               << "," << prior.keyframe_hypotheses_tested
               << "," << prior.keyframe_hypotheses_accepted
               << "," << prior.keyframe_hypothesis_consensus_records
               << "," << (prior.keyframe_hypothesis_consensus_used ? 1 : 0)
               << "," << (prior.keyframe_hypothesis_union_validated ? 1 : 0)
               << "," << (prior.keyframe_hypotheses_ambiguous ? 1 : 0)
               << "," << prior.keyframe_hypothesis_winner_id;
        WriteTrackingFactorReportValues(report, optimizationStats);
        report << "," << (fixedScaleImuBootstrap ? 1 : 0)
               << "," << (snapshotVisualMetricWorldInstalled ? 1 : 0)
               << "," << (fixedScaleImuBootstrap && slamMetricReady &&
                              atlasReferenceInstalled ? 1 : 0)
               << "," << (fixedScaleUpdateReady ? 1 : 0)
               << "," << slamSnapshot.gravity_world.x()
               << "," << slamSnapshot.gravity_world.y()
               << "," << slamSnapshot.gravity_world.z() << "\n";

        ++processed;
        if (processed == 1 || processed % 30 == 0) {
            std::cout << "[visual-localization] frame=" << processed
                      << " source=" << rgb.index
                      << " mode=" << modeName
                      << " prior=" << (priorUsable ? "accepted" : "rejected")
                      << " pnp_slam_rejected="
                      << (priorRejectedBySlamConsistency ? 1 : 0)
                      << " matches=" << prior.descriptor_matches
                      << " inliers=" << prior.inliers
                      << " rmse=" << prior.reprojection_rmse
                      << " slam=" << slamState
                      << " bridge="
                      << ORB_SLAM3::GlobalAnchorStateName(bridge.State())
                      << " pose=" << poseSource << std::endl;
        }

        if (installAtlasAfterFrame) {
            // The frame's observations were captured before this transform.
            // Recheck the recovery epoch as well as the map generation before
            // the System transaction performs its final locked version check.
            const ORB_SLAM3::TrackingFrameSnapshot preInstallSnapshot =
                slam.GetTrackingFrameSnapshot();
            const bool installSnapshotCurrent = !atlasInstallReinitializeImu ||
                (preInstallSnapshot.valid &&
                 preInstallSnapshot.map == currentLocalMap &&
                 preInstallSnapshot.map_id == localMapId &&
                 preInstallSnapshot.coordinate_revision == localCoordinateRevision &&
                 preInstallSnapshot.visual_recovery_epoch == visualRecoveryEpoch);
            if (installSnapshotCurrent && slam.ApplyGlobalMapTransform(
                    atlasInstallMapFromLocal, atlasInstallScale, currentLocalMap,
                    localMapId, localCoordinateRevision,
                    options.deterministic_step && backendSynchronized,
                    options.deterministic_step && backendSynchronized,
                    atlasInstallReinitializeImu)) {
                if (previousSlamPoseValid) {
                    previousSlamCameraFromLocal =
                        TransformCameraByWorldSimilarity(
                            previousSlamCameraFromLocal,
                            atlasInstallMapFromLocal, atlasInstallScale);
                }
                if (stitchedPreviousLocalValid) {
                    stitchedPreviousCameraFromLocal =
                        TransformCameraByWorldSimilarity(
                            stitchedPreviousCameraFromLocal,
                            atlasInstallMapFromLocal, atlasInstallScale);
                }
                atlasReferenceMap = currentLocalMap;
                atlasReferenceMapId = localMapId;
                ++atlasReferenceInstallations;
                const ORB_SLAM3::TrackingFrameSnapshot installedSnapshot =
                    slam.GetTrackingFrameSnapshot();
                if (installedSnapshot.valid &&
                    installedSnapshot.map == currentLocalMap &&
                    installedSnapshot.map_id == localMapId) {
                    currentLocalCoordinateRevision =
                        installedSnapshot.coordinate_revision;
                    if (atlasInstallReinitializeImu) {
                        visualMetricWorldInstalled =
                            installedSnapshot.external_world_installed;
                        atlasReferenceInstalled = visualMetricWorldInstalled &&
                            installedSnapshot.imu_initialized;
                        ++visualMetricWorldInstallations;
                        previousMetricReady = false;
                        previousImuBa2 = false;
                    } else {
                        atlasReferenceInstalled = true;
                    }
                    localCoordinateRevisionInitialized = true;
                    // The pre-install snapshot and the bridge anchors above
                    // were expressed in the old Atlas revision.  The
                    // installation advances the map revision atomically;
                    // carry that new generation into the cached previous
                    // pose so the next frame can form a valid relative step.
                    if (previousSlamPoseValid &&
                        previousSlamMap == currentLocalMap &&
                        previousSlamMapId == localMapId) {
                        previousSlamCoordinateRevision =
                            installedSnapshot.coordinate_revision;
                    }
                }
                if (atlasInstallReinitializeImu &&
                    fixedScaleImuBootstrap && mapVioExclusive &&
                    installedSnapshot.valid && installedSnapshot.pose_valid &&
                    installedSnapshot.external_world_installed &&
                    mapVioLastFrame < 0 && mapVioBootstrapFrames.empty()) {
                    // This is the first frame whose coordinates have been
                    // transformed into the metric reference world. Preserve
                    // its post-transform pose and the independent match that
                    // authorized installation; earlier local poses had an
                    // unverified monocular scale and cannot be replayed here.
                    MapVioBootstrapFrame cached;
                    cached.map_id = static_cast<uint64_t>(
                        installedSnapshot.map_id);
                    cached.coordinate_revision =
                        installedSnapshot.coordinate_revision;
                    cached.recovery_epoch =
                        installedSnapshot.visual_recovery_epoch;
                    cached.input.metric_ready = true;
                    cached.input.initial_state.frame_id =
                        static_cast<uint64_t>(rgb.index);
                    cached.input.initial_state.timestamp = timestamp;
                    const Sophus::SE3d cameraFromOdom =
                        installedSnapshot.camera_from_local.cast<double>();
                    cached.input.initial_state.odom_from_body =
                        cameraFromOdom.inverse() *
                        mapVioConfig.calibration.mTbc.cast<double>().inverse();
                    PopulateMapVioVisualObservations(
                        installedSnapshot, prior, priorUsable, rgb.index,
                        mapVioConfig.calibration.mTbc.cast<double>(),
                        &cached.input);
                    mapVioBootstrapFrames.push_back(std::move(cached));
                    std::cout << "[visual-localization] Map-VIO metric cache "
                                 "starts at Atlas installation frame "
                              << rgb.index << " map_id="
                              << installedSnapshot.map_id << " revision="
                              << installedSnapshot.coordinate_revision
                              << " map_anchor="
                              << (mapVioBootstrapFrames.back().input.has_map_anchor ? 1 : 0)
                              << std::endl;
                }
                if (atlasInstallReinitializeImu) {
                    visualBootstrap.Reset();
                    visualBootstrapFrozen = false;
                }
                // All old anchor samples referred to the pre-installation
                // local world.  Start a new identity bridge for subsequent
                // absolute matches instead of applying the old transform a
                // second time.
                bridge.AdoptInstalledCoordinateFrame();
                std::cout << "[visual-localization] installed Atlas in "
                             "reference-map coordinates at frame "
                          << rgb.index << " map_id=" << localMapId
                          << " revision=" << currentLocalCoordinateRevision
                          << " scale=" << atlasInstallScale
                          << " visual_metric_world="
                          << (visualMetricWorldInstalled ? 1 : 0)
                          << " imu_reinitialized="
                          << (atlasInstallReinitializeImu ? 1 : 0)
                          << " imu_ready="
                          << (installedSnapshot.imu_initialized ? 1 : 0)
                          << std::endl;
            } else {
                if (atlasInstallReinitializeImu)
                    ++visualMetricWorldInstallFailures;
                std::cerr << "[visual-localization] failed to install "
                             "stable Atlas/reference transform at frame "
                          << rgb.index
                          << " snapshot_current=" << (installSnapshotCurrent ? 1 : 0)
                          << " scale=" << atlasInstallScale << std::endl;
            }
        }
        if (fixedScaleImuBootstrap && !deterministicBarrierFailed &&
            rgb.index - lastFixedScaleImuAttemptFrame >= 10) {
            // This is a tracking frame boundary. The snapshot map lock above
            // is released, so System can pause both backend threads before
            // locking, solving and committing the new inertial state.
            const ORB_SLAM3::TrackingFrameSnapshot initializationSnapshot =
                slam.GetTrackingFrameSnapshot();
            if (initializationSnapshot.valid && initializationSnapshot.map &&
                initializationSnapshot.external_world_installed &&
                !initializationSnapshot.imu_initialized &&
                initializationSnapshot.map_has_keyframes) {
                lastFixedScaleImuAttemptFrame = rgb.index;
                ++fixedScaleImuAttempts;
                ORB_SLAM3::FixedScaleImuInitializer::Report initializationReport;
                ORB_SLAM3::FixedScaleImuInitializer::Result initializedState;
                std::string initializationError;
                const bool initialized = slam.TryInitializeFixedScaleIMU(
                    initializationSnapshot.map, initializationSnapshot.map_id,
                    initializationSnapshot.coordinate_revision,
                    &initializationReport, &initializationError,
                    &initializedState);
                const ORB_SLAM3::TrackingFrameSnapshot initializedSnapshot =
                    slam.GetTrackingFrameSnapshot();
                const bool initializationCurrent = initialized &&
                    initializedSnapshot.valid && initializedSnapshot.map &&
                    initializedSnapshot.map == initializationSnapshot.map &&
                    initializedSnapshot.map_id == initializationSnapshot.map_id &&
                    initializedSnapshot.coordinate_revision ==
                        initializationSnapshot.coordinate_revision &&
                    initializedSnapshot.visual_recovery_epoch ==
                        initializationSnapshot.visual_recovery_epoch &&
                    initializedSnapshot.external_world_installed &&
                    initializedSnapshot.imu_initialized;
                std::cout << "[visual-localization] fixed-scale IMU attempt: frame="
                          << rgb.index << " map_id=" << initializationSnapshot.map_id
                          << " revision=" << initializationSnapshot.coordinate_revision
                          << " accepted=" << (initializationCurrent ? 1 : 0)
                          << " keyframes=" << initializationReport.keyframes
                          << " imu_links=" << initializationReport.imu_links
                          << " duration_s=" << initializationReport.duration
                          << " whitened_rms=" << initializationReport.whitened_rms
                          << " reintegrated_rms="
                          << initializationReport.reintegrated_whitened_rms
                          << " data_rank=" << initializationReport.data_rank
                          << " reason=" << initializationReport.reason
                          << " error=" << initializationError << std::endl;
                if (initializationCurrent) {
                    visualMetricWorldInstalled = true;
                    atlasReferenceInstalled = true;
                    atlasReferenceMap = initializedSnapshot.map;
                    atlasReferenceMapId = initializedSnapshot.map_id;
                    ++fixedScaleImuReadyTransitions;
                    fixedScaleImuReadyMapRevisions[
                        static_cast<uint64_t>(initializedSnapshot.map_id)] =
                        initializedSnapshot.coordinate_revision;
                    currentLocalCoordinateRevision =
                        initializedSnapshot.coordinate_revision;
                    projectionMotionValid = false;
                    if (initializedSnapshot.pose_valid && previousSlamPoseValid &&
                        previousSlamMap == initializedSnapshot.map &&
                        previousSlamMapId == initializedSnapshot.map_id) {
                        previousSlamCameraFromLocal = initializedSnapshot.camera_from_local;
                        previousSlamCoordinateRevision = initializedSnapshot.coordinate_revision;
                    }
                    if (initializedSnapshot.pose_valid && stitchedPreviousLocalValid &&
                        stitchedPreviousMapId == initializedSnapshot.map_id)
                        stitchedPreviousCameraFromLocal = initializedSnapshot.camera_from_local;
                    std::cout << "[visual-localization] fixed-scale IMU committed: frame="
                              << rgb.index << " gravity_map="
                              << initializedSnapshot.gravity_world.transpose()
                              << " ba1=" << (initializedSnapshot.imu_ba1 ? 1 : 0)
                              << " ba2=" << (initializedSnapshot.imu_ba2 ? 1 : 0)
                              << std::endl;
                    if (mapVioExclusive && !mapVioBootstrapFrames.empty()) {
                        std::string replayError;
                        if (!ReplayMapVioBootstrapFrames(
                                mapVioBootstrapFrames, initializedState,
                                static_cast<uint64_t>(initializedSnapshot.map_id),
                                initializedSnapshot.coordinate_revision,
                                initializedSnapshot.visual_recovery_epoch,
                                mapVioConfig, &mapVioBackend,
                                &mapVioLastFrame,
                                &mapVioAcceptedFrames, &mapVioRejectedFrames,
                                &mapVioResult, &mapVioPoseValid, &replayError)) {
                            std::cerr << "[visual-localization] Map-VIO bootstrap "
                                         "replay rejected: " << replayError
                                      << "; cached history discarded" << std::endl;
                            mapVioBootstrapFrames.clear();
                            mapVioLastFrame = -1;
                            if (mapVioBackend) mapVioBackend->Reset();
                            mapVioSegmentMapId =
                                std::numeric_limits<uint64_t>::max();
                            mapVioSegmentRevision =
                                std::numeric_limits<uint64_t>::max();
                            mapVioSegmentRecoveryEpoch =
                                std::numeric_limits<uint64_t>::max();
                            mapVioPoseValid = false;
                        } else {
                            mapVioBootstrapFrames.clear();
                            mapVioSegmentMapId = static_cast<uint64_t>(
                                initializedSnapshot.map_id);
                            mapVioSegmentRevision =
                                initializedSnapshot.coordinate_revision;
                            mapVioSegmentRecoveryEpoch =
                                initializedSnapshot.visual_recovery_epoch;
                        }
                    }
                } else {
                    ++fixedScaleImuRejections;
                }
            }
        }
        if (deterministicBarrierFailed)
            break;
    }

    const auto localizationLoopEndTime = std::chrono::steady_clock::now();
    if (options.deterministic_step)
        slam.EndDeterministicStep();

    bool finalizedLocalMappingIdle = false;
    int finalizedLocalMappingRemainingKeyframes = 0;
    int finalizedLoopClosingRemainingKeyframes = 0;
    double finalizedLocalMappingWaitMs = 0.0;
    bool finalizedMappingBackendsIdle = false;
    if (finalizedBridgeReplayEnabled || postScanOnlyMapUpdateMode) {
        const auto waitStart = std::chrono::steady_clock::now();
        const bool mappingWorkersDrained =
            slam.WaitForMappingBackendsIdle(
                options.finalized_update_wait_ms,
                &finalizedLocalMappingRemainingKeyframes,
                &finalizedLoopClosingRemainingKeyframes);
        finalizedMappingBackendsIdle = mappingWorkersDrained &&
            finalizedLocalMappingRemainingKeyframes == 0 &&
            finalizedLoopClosingRemainingKeyframes == 0;
        finalizedLocalMappingIdle = finalizedMappingBackendsIdle;
        finalizedLocalMappingWaitMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - waitStart).count();
    }
    std::string flushError;
    if (!slam.FlushOnlineMapVio(&flushError)) {
        std::cerr << "[visual-localization] final online VIO flush failed: "
                  << flushError << std::endl;
        slam.Shutdown();
        return false;
    }
    slam.Shutdown();
    if (priorMapObservationsEnabled && EnvironmentInt("ROOM_MAPPING_FINAL_MAP_REPROJECTION_BA", 1) != 0) {
        std::string finalBaError;
        if (!slam.OptimizeFinalMapReprojections(10, &finalBaError)) {
            std::cerr << "[visual-localization] final map reprojection BA failed: "
                      << finalBaError << std::endl;
            return false;
        }
    }
    if (onlineMapVioEnabled) {
        ORB_SLAM3::MapVioBackend::Result finalWindow;
        if (slam.GetOnlineMapVioSnapshot(&finalWindow, true)) {
            const auto generation = onlineSegmentGenerations.find(
                finalWindow.history_segment_id);
            if (generation != onlineSegmentGenerations.end()) {
                OnlineLocalVioSegment segment;
                segment.map_id = generation->second.first;
                segment.coordinate_revision = generation->second.second;
                segment.result = std::move(finalWindow);
                onlineLocalVioSegments.push_back(std::move(segment));
            }
        }
    }
    const auto finalOptimizationEndTime = std::chrono::steady_clock::now();
    if (mapVioBackend) {
        AccumulateMapVioBackendHistory(
            mapVioBackend.get(), &mapVioHistoryRows);
    }
    if (onlineMapVioEnabled && independentMapVioBackendEnabled) {
        for (const auto& segment : onlineLocalVioSegments) {
            ORB_SLAM3::MapVioBackend::Result inputOrderHistory = segment.result;
            for (auto& state : inputOrderHistory.history_states) {
                const auto row = std::find_if(localSlamTrajectoryRows.begin(),
                    localSlamTrajectoryRows.end(), [&](const LocalSlamTrajectoryRow& value) {
                        return value.timestamp == state.timestamp;
                    });
                if (row != localSlamTrajectoryRows.end()) {
                    state.frame_id = static_cast<uint64_t>(row->frame_index);
                }
            }
            AccumulateMapVioHistory(inputOrderHistory, &mapVioHistoryRows);
        }
    }
    if ((mapVioBackend || (onlineMapVioEnabled && independentMapVioBackendEnabled)) &&
        !WriteMapVioHistory(mapVioHistoryPath, mapVioHistoryRows, &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }
    const bool trajectoryWritten = independentCoordinateMode
        ? WriteIndependentLocalSlamTrajectory(
              options.slam_trajectory_output, localSlamTrajectoryRows,
              slam, onlineLocalVioSegments,
              &error)
        : WriteFinalizedSlamTrajectory(
              options.slam_trajectory_output, slam, &error, startFrame);
    if (!trajectoryWritten) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }
    report.close();
    if (localizationAbReport.is_open()) localizationAbReport.close();
    // Finish both diagnostic streams before any scan-end map transaction.
    // Buffered output errors must not leave an apparently completed map run.
    for (std::ofstream* stream : {&pnpMatchReport,&pnpPoseReport}) {
        if (!stream->is_open()) continue;
        stream->flush();
        const bool flushed = stream->good();
        stream->close();
        if (!flushed || !stream->good()) {
            std::cerr << "[visual-localization] failed finalizing PnP reports" << std::endl;
            return false;
        }
    }

    const auto WriteRuntimePhases = [&]() -> bool {
        const auto queryEndTime = std::chrono::steady_clock::now();
        const auto secondsBetween = [](const std::chrono::steady_clock::time_point& start,
                                       const std::chrono::steady_clock::time_point& finish) {
            return std::chrono::duration<double>(finish - start).count();
        };
        const std::string runtimePhasesPath = (fs::path(reportPath).parent_path() / "runtime_phases.json").string();
        std::ofstream runtimePhases(runtimePhasesPath);
        runtimePhases << std::setprecision(17)
            << "{\n  \"setup_seconds\": " << secondsBetween(queryStartTime, localizationLoopStartTime)
            << ",\n  \"localization_seconds\": " << secondsBetween(localizationLoopStartTime, localizationLoopEndTime)
            << ",\n  \"final_optimization_seconds\": " << secondsBetween(localizationLoopEndTime, finalOptimizationEndTime)
            << ",\n  \"map_maintenance_seconds\": " << secondsBetween(finalOptimizationEndTime, queryEndTime)
            << ",\n  \"query_total_seconds\": " << secondsBetween(queryStartTime, queryEndTime)
            << ",\n  \"native_map_backend\": " << (nativeMapBackendEnabled ? "true" : "false")
            << ",\n  \"note\": \"exclusive wall-time phases; final optimization includes worker drain; map maintenance includes final history and whole-scan update; offline GT audits are timed by the runner\"\n}\n";
        if(!runtimePhases) {
            std::cerr << "[visual-localization] failed to write runtime phases: " << runtimePhasesPath << std::endl;
            return false;
        }
        return true;
    };

    const std::string maintenanceStageOutput = primaryUpdateOutput + ".maintenance.vmap";
    const ORB_SLAM3::VisualKeyframeIndexConfig keyframeIndexConfig =
        MakeKeyframeIndexConfig(options);

    auto SaveUpdatedMap = [&](const ORB_SLAM3::VisualFeatureMap& map,
                              const std::string& outputPath,
                              const char* policyName,
                              const char* diagnosticLabel,
                              const ORB_SLAM3::VisualKeyframeIndex*
                                  baseKeyframeIndex,
                              std::size_t baseFeatureCount,
                              const ORB_SLAM3::VisualCameraModel& saveCamera,
                              const ORB_SLAM3::VisualFeatureObservationVector&
                                  observations,
                              const ORB_SLAM3::
                                  VisualFeatureObservationAssociationVector&
                                  associations,
                              const ORB_SLAM3::SparseRgbVoxelAuditReport*
                                  provenanceAudit) -> bool {
        const bool saveBelief = beliefAdapter &&
            &map == primaryUpdateMap && (outputPath == primaryUpdateOutput ||
                                       outputPath == maintenanceStageOutput);
        const std::string beliefOutput =
            ORB_SLAM3::FeatureMapBeliefAdapter::RepositoryPath(outputPath);
        const std::string stagedBelief = saveBelief
            ? GroundTruthTemporaryPath(beliefOutput, "query-belief")
            : std::string();
        fs::path updatePath(outputPath);
        if (!updatePath.parent_path().empty()) {
            fs::create_directories(updatePath.parent_path());
        }

        // Build and validate the sidecar before publishing either artifact.
        // A sidecar extension is all-or-nothing: every appended feature must
        // have a retained real-query record. Publishing the map first used to
        // leave a new .vmap paired with an inherited prefix-only .kidx when
        // even one appended feature lacked coverage.
        const std::string updatedIndexPath =
            DefaultKeyframeIndexPath(outputPath);
        std::unique_ptr<ORB_SLAM3::VisualKeyframeIndex> extendedIndex;
        const ORB_SLAM3::VisualKeyframeIndex* indexToSave = nullptr;
        ORB_SLAM3::VisualKeyframeIndexExtensionReport extensionReport;
        const bool hasAppearanceObservations = std::any_of(
            observations.begin(), observations.end(), [](const auto& observation) {
                return observation.observation_origin == static_cast<uint8_t>(
                    ORB_SLAM3::VisualObservationOrigin::POST_SCAN_PRIOR_APPEARANCE);
            });
        if (baseKeyframeIndex && options.keyframe_index) {
            extendedIndex.reset(new ORB_SLAM3::VisualKeyframeIndex());
            std::string indexError;
            // Scheme 3 may re-estimate an existing landmark position while
            // preserving its feature index and descriptor. Rebind a local
            // sidecar copy to the current prefix before extending it;
            // otherwise the old geometric fingerprint is treated as stale.
            ORB_SLAM3::VisualKeyframeIndex reboundIndex;
            if (!reboundIndex.SetRecords(
                    baseKeyframeIndex->Records(),
                    baseKeyframeIndex->IndexedFeatureCount(), &indexError,
                    baseKeyframeIndex->FeatureFingerprint(),
                    baseKeyframeIndex->ReferenceFeatureCount()) ||
                !reboundIndex.RefreshFeatureFingerprint(
                    map, &indexError, false)) {
                std::cerr << "[visual-localization] " << policyName
                          << " update not committed: cannot rebind query "
                             "keyframe index to the updated map: "
                          << indexError << std::endl;
                return false;
            }
            bool indexReady = false;
            if (map.Size() == baseFeatureCount && !hasAppearanceObservations &&
                (!simpleWholeScanUpdate || observations.empty())) {
                // A query can legitimately finish with no accepted new
                // landmarks. Preserve the existing sidecar in that case so
                // --update-output still produces a valid next-generation
                // map/index pair and a later query can continue from it.
                indexReady = extendedIndex->SetRecords(
                    reboundIndex.Records(), reboundIndex.IndexedFeatureCount(),
                    &indexError, reboundIndex.FeatureFingerprint(),
                    reboundIndex.ReferenceFeatureCount());
            } else {
                indexReady = reboundIndex.ExtendWithObservations(
                    map, baseFeatureCount, observations, associations,
                    keyframeIndexConfig, extendedIndex.get(),
                    &extensionReport, &indexError,
                    hasAppearanceObservations || simpleWholeScanUpdate);
            }
            if (!indexReady) {
                if (simpleWholeScanUpdate) {
                    const std::string coverageReason = indexError;
                    // Retrieval capacity is not occupancy evidence. Preserve
                    // valid inherited views and bind their stable ID namespace
                    // to this map. Verified suffix descriptors remain directly
                    // searchable even without a stored KF record for every point.
                    indexReady = extendedIndex->SetRecords(
                        reboundIndex.Records(), map.Size(), &indexError,
                        map.PrefixFingerprint(map.Size()),
                        reboundIndex.ReferenceFeatureCount());
                    if (indexReady)
                        std::cout << "[visual-localization] preserving inherited query index: "
                                  << coverageReason << "; occupied landmarks retained"
                                  << std::endl;
                }
            }
            if (!indexReady) {
                std::cerr << "[visual-localization] " << policyName
                          << " update not committed: query keyframe records "
                             "do not cover the updated map: " << indexError
                          << " appended_features="
                          << extensionReport.appended_features
                          << " covered="
                          << extensionReport.appended_features_covered
                          << " insufficient_descriptor_frames="
                          << extensionReport.insufficient_descriptor_frames
                          << std::endl;
                return false;
            }
            if (!extendedIndex->CompatibleWithFeatureMap(map)) {
                std::cerr << "[visual-localization] " << policyName
                          << " update not committed: extended keyframe index "
                             "is incompatible with the updated feature map"
                          << std::endl;
                return false;
            }
            indexToSave = extendedIndex.get();
        }

        if (!options.session_track_diagnostics_prefix.empty()) {
            const std::string diagnosticPath =
                options.session_track_diagnostics_prefix + "_" +
                diagnosticLabel + "_feature_observations.csv";
            if (!WriteFeatureObservationDiagnostics(
                    diagnosticPath, map, baseFeatureCount,
                    observations, associations, &error)) {
                std::cerr << "[visual-localization] " << policyName
                          << " feature-observation diagnostics failed: "
                          << error << std::endl;
                return false;
            }
            std::cout << "[visual-localization] " << policyName
                      << " feature-observation diagnostics written: "
                      << diagnosticPath << std::endl;
            if (provenanceAudit && !observations.empty()) {
                ORB_SLAM3::VisualFeatureObservationVector geometryObservations;
                ORB_SLAM3::VisualFeatureObservationAssociationVector geometryAssociations;
                for (std::size_t i = 0; i < observations.size(); ++i) {
                    if (observations[i].observation_origin == static_cast<uint8_t>(
                            ORB_SLAM3::VisualObservationOrigin::POST_SCAN_PRIOR_APPEARANCE)) continue;
                    geometryObservations.push_back(observations[i]);
                    geometryAssociations.push_back(associations[i]);
                }
                const std::string provenancePath =
                    options.session_track_diagnostics_prefix + "_" +
                    diagnosticLabel + "_feature_provenance.csv";
                if (!WriteFeatureTrackProvenance(
                        provenancePath, map, baseFeatureCount,
                        geometryObservations, geometryAssociations, *provenanceAudit,
                        &error)) {
                    std::cerr << "[visual-localization] " << policyName
                              << " feature provenance failed: " << error
                              << std::endl;
                    return false;
                }
                std::cout << "[visual-localization] " << policyName
                          << " feature provenance written: "
                          << provenancePath << std::endl;
            }
        }

        fs::path updatedIndexOutput(updatedIndexPath);
        if (!updatedIndexOutput.parent_path().empty()) {
            fs::create_directories(updatedIndexOutput.parent_path());
        }
        const std::string stagedMapPath =
            GroundTruthTemporaryPath(outputPath, "query-map");
        const std::string stagedIndexPath = indexToSave
            ? GroundTruthTemporaryPath(updatedIndexPath, "query-index")
            : std::string();
        const auto RemoveStagedUpdate = [&]() {
            boost::system::error_code removeError;
            if (fs::exists(stagedMapPath)) {
                fs::remove(stagedMapPath, removeError);
            }
            if (!stagedIndexPath.empty() && fs::exists(stagedIndexPath)) {
                removeError.clear();
                fs::remove(stagedIndexPath, removeError);
            }
            if (!stagedBelief.empty() && fs::exists(stagedBelief)) {
                removeError.clear();
                fs::remove_all(stagedBelief, removeError);
            }
        };
        if (!map.SaveAtomic(stagedMapPath, saveCamera, &error)) {
            RemoveStagedUpdate();
            std::cerr << "[visual-localization] " << policyName
                      << " staged feature-map save failed: " << error
                      << std::endl;
            return false;
        }
        if (indexToSave &&
            !indexToSave->SaveAtomic(stagedIndexPath, &error)) {
            RemoveStagedUpdate();
            std::cerr << "[visual-localization] " << policyName
                      << " staged keyframe-index save failed: " << error
                      << std::endl;
            return false;
        }

        ORB_SLAM3::VisualFeatureMap stagedMap;
        ORB_SLAM3::VisualCameraModel stagedCamera;
        if (!ORB_SLAM3::VisualFeatureMap::Load(
                stagedMapPath, &stagedMap, &stagedCamera, &error)) {
            RemoveStagedUpdate();
            std::cerr << "[visual-localization] " << policyName
                      << " staged feature-map verification failed: " << error
                      << std::endl;
            return false;
        }
        if (indexToSave) {
            ORB_SLAM3::VisualKeyframeIndex stagedIndex;
            if (!ORB_SLAM3::VisualKeyframeIndex::Load(
                    stagedIndexPath, &stagedIndex, &error) ||
                !stagedIndex.CompatibleWithFeatureMap(stagedMap)) {
                if (error.empty()) {
                    error = "staged keyframe index is incompatible with the "
                            "staged feature map";
                }
                RemoveStagedUpdate();
                std::cerr << "[visual-localization] " << policyName
                          << " staged map/index verification failed: "
                          << error << std::endl;
                return false;
            }
        }

        std::vector<GroundTruthArtifact> updateArtifacts;
        if (saveBelief) {
            ORB_SLAM3::FeatureMapBeliefAdapter verifiedBelief;
            if (!beliefAdapter->Save(stagedBelief, map, &error) ||
                !verifiedBelief.Load(stagedBelief, stagedMap, &error)) {
                RemoveStagedUpdate();
                std::cerr << "[visual-localization] staged belief verification "
                             "failed: " << error << std::endl;
                return false;
            }
        }
        updateArtifacts.push_back(
            {outputPath, stagedMapPath, std::string(),
             GroundTruthArtifactRole::FEATURE_MAP});
        // Removing an old destination sidecar is part of replacing a map
        // when this run cannot produce a compatible index. This prevents a
        // stale sidecar from being mistaken for the new generation.
        updateArtifacts.push_back(
            {updatedIndexPath, stagedIndexPath, std::string(),
             GroundTruthArtifactRole::KEYFRAME_INDEX});
        // Include the belief sidecar in rollback and replacement, even for a
        // diagnostic arm that cannot produce one (remove any stale sidecar).
        updateArtifacts.push_back(
            {beliefOutput, stagedBelief, std::string(),
             GroundTruthArtifactRole::BELIEF_REPOSITORY});
        if (!CommitGroundTruthArtifacts(&updateArtifacts, &error)) {
            RemoveStagedUpdate();
            std::cerr << "[visual-localization] " << policyName
                      << " map/index commit failed: " << error << std::endl;
            return false;
        }

        if (saveBelief) {
            beliefUpdateReport.repository_saved = true;
            std::cout << "[visual-localization] belief repository written: "
                      << beliefOutput << std::endl;
        }

        if (indexToSave) {
            std::cout << "[visual-localization] " << policyName
                      << " query keyframe records: associated="
                      << extensionReport.associated_observations
                      << " frame_duplicates="
                          << extensionReport.duplicate_frame_landmarks
                          << " candidates=" << extensionReport.candidate_frames
                          << " candidate_records="
                          << extensionReport.candidate_records
                          << " split_records=" << extensionReport.split_records
                          << " insufficient_descriptor_frames="
                          << extensionReport.insufficient_descriptor_frames
                          << " capacity_dropped="
                          << extensionReport.capacity_dropped_frames
                          << " capacity_dropped_records="
                          << extensionReport.capacity_dropped_records
                      << " records_added=" << extensionReport.records_added
                      << " descriptor_references_added="
                      << extensionReport.descriptor_references_added
                      << " appended_covered="
                      << extensionReport.appended_features_covered << "/"
                      << extensionReport.appended_features << std::endl;
            std::cout << "[visual-localization] " << policyName
                      << " keyframe index written: " << updatedIndexPath
                      << std::endl;
        }
        return true;
    };

    if (simpleWholeScanUpdate) {
        const auto updateStart = std::chrono::steady_clock::now();
        ORB_SLAM3::VisualFeatureObservationVector scanObservations;
        std::vector<ORB_SLAM3::ObservationDelta::KeyFrameView> scanViews;
        std::size_t acceptedMaps = 0, rejectedMaps = 0, finalPoints = 0;
        std::ofstream alignmentReport(postScanAlignmentPath);
        if (!alignmentReport) {
            error = "cannot open whole-scan alignment report";
            return false;
        }
        alignmentReport << "map_id,accepted,source_points,target_points,feature_matches,"
                           "ransac_inliers,icp_fitness_m2,voxel_overlap,scale,usable_landmarks,"
                           "observations,reason,raw_source_points,rejected_landmarks,"
                           "rejected_insufficient_observations,rejected_insufficient_parallax,"
                           "rejected_position_uncertainty,minimum_parallax_deg,maximum_position_sigma_m";
        for (int row = 0; row < 4; ++row)
            for (int col = 0; col < 4; ++col)
                alignmentReport << ",map_from_local_" << row << col;
        alignmentReport << '\n' << std::setprecision(9);
        auto maps = slam.GetAllMaps();
        std::sort(maps.begin(), maps.end(), [](auto* a, auto* b) {
            return a && b ? a->GetId() < b->GetId() : a != nullptr;
        });
        // Every live Atlas map has its own gauge. Never concatenate unrelated
        // coordinates; register each complete map once to the same frozen prior.
        for (ORB_SLAM3::Map* finalMap : maps) {
            if (!finalMap || finalMap->IsBad()) continue;
            ORB_SLAM3::LegacyMonoMapUpdate::Config config;
            config.voxel_size = beliefAdapter->GetConfig().voxel_size;
            config.robot_id = beliefAdapter->GetConfig().robot_id;
            config.metric_alignment = true;
            if (relaxedUpdateProfile) {
                config.ApplyRelaxedUpdateProfile();
            }
            ORB_SLAM3::LegacyMonoMapUpdate::Result registered;
            std::string registrationError;
            const bool accepted = finalizedMappingBackendsIdle &&
                finalMap->isImuInitialized() &&
                ORB_SLAM3::LegacyMonoMapUpdate::Build(finalMap, *primaryUpdateMap,
                    beliefAdapter->Belief(), config, &registered, &registrationError);
            if (!accepted && registrationError.empty())
                registrationError = finalizedMappingBackendsIdle
                    ? "IMU metric map not initialized" : "mapping backends did not drain";
            finalPoints += registered.final_map_points;
            std::cout << "[visual-localization] whole-map point quality: map=" << finalMap->GetId()
                      << " raw=" << registered.final_map_points
                      << " registration=" << registered.registration_source_points
                      << " rejected=" << registered.rejected_landmarks
                      << " insufficient_observations=" << registered.rejected_insufficient_observations
                      << " insufficient_parallax=" << registered.rejected_insufficient_parallax
                      << " position_uncertainty=" << registered.rejected_position_uncertainty
                      << " minimum_parallax_deg=" << config.minimum_parallax_deg
                      << " maximum_position_sigma_m=" << config.maximum_position_sigma_m << std::endl;
            alignmentReport << finalMap->GetId() << ',' << (accepted ? 1 : 0) << ','
                << registered.registration_source_points << ',' << registered.prior_map_points << ','
                << registered.alignment.featureMatches << ','
                << registered.alignment.ransacInliers << ','
                << registered.alignment.selectedIcpFitness << ','
                << registered.alignment.selectedVoxelOverlap << ','
                << registered.alignment.finalScale << ',' << registered.usable_landmarks << ','
                << registered.observations.size() << ',' << CsvSafe(registrationError) << ','
                << registered.final_map_points << ',' << registered.rejected_landmarks << ','
                << registered.rejected_insufficient_observations << ','
                << registered.rejected_insufficient_parallax << ','
                << registered.rejected_position_uncertainty << ','
                << config.minimum_parallax_deg << ',' << config.maximum_position_sigma_m;
            for (int row = 0; row < 4; ++row)
                for (int col = 0; col < 4; ++col)
                    alignmentReport << ',' << registered.map_from_local(row,col);
            alignmentReport << '\n';
            if (!accepted) {
                ++rejectedMaps;
                std::cout << "[visual-localization] whole-map update registration rejected: map="
                          << finalMap->GetId() << " reason=" << registrationError << std::endl;
                continue;
            }
            ++acceptedMaps;
            scanObservations.insert(scanObservations.end(), registered.observations.begin(),
                                    registered.observations.end());
            scanViews.insert(scanViews.end(), registered.views.begin(), registered.views.end());
        }
        alignmentReport.flush();
        const bool alignmentWritten = alignmentReport.good();
        alignmentReport.close();
        if (!alignmentWritten || !alignmentReport.good()) {
            error = "failed writing whole-scan alignment report";
            return false;
        }
        ORB_SLAM3::VisualFeatureObservationAssociationVector associations;
        ORB_SLAM3::VisualFeatureMapUpdateConfig fusionConfig;
        fusionConfig.max_features = options.max_features;
        fusionConfig.landmark_budget_voxel_size_m = beliefAdapter->GetConfig().voxel_size;
        fusionConfig.refine_existing_geometry = false;
        if (acceptedMaps > 0 && !beliefAdapter->Update(primaryUpdateMap, scanObservations,
                fusionConfig, &associations, &beliefUpdateReport, &error, scanViews)) {
            std::cerr << "[visual-localization] whole-scan probability fusion failed: "
                      << error << std::endl;
            return false;
        }
        // Even a scan without a registrable map keeps a valid unchanged bundle
        // for the next run; the report distinguishes this from an actual update.
        if (!SaveUpdatedMap(*primaryUpdateMap, primaryUpdateOutput, "whole-scan", "primary",
                primaryUpdateIndex, primaryBaseFeatureCount, primaryUpdateCamera,
                scanObservations, associations, nullptr)) return false;
        const auto done = std::chrono::steady_clock::now();
        const double updateMs = std::chrono::duration<double,std::milli>(done-updateStart).count();
        const double queryMs = std::chrono::duration<double,std::milli>(done-queryStartTime).count();
        std::size_t active = 0;
        for (const auto& feature : primaryUpdateMap->Features())
            if (feature.lifecycle != ORB_SLAM3::VisualFeatureLifecycleState::OBSOLETE &&
                feature.lifecycle != ORB_SLAM3::VisualFeatureLifecycleState::REPLACED) ++active;
        std::cout << "[visual-localization] query finished: processed=" << processed
                  << " prior_accepted=" << priorAcceptedCount
                  << " local_fallback=" << localFallbackCount << " no_pose=" << noPoseCount
                  << " skipped_rgb=" << skippedRgb << " skipped_depth=" << skippedDepth
                  << " belief_robot_id=" << beliefAdapter->GetConfig().robot_id
                  << " update_pipeline=legacy_whole_scan"
                  << " post_scan_map_alignment_accepted=" << acceptedMaps
                  << " post_scan_map_alignment_rejected=" << rejectedMaps
                  << " post_scan_map_source_points=" << finalPoints
                  << " belief_hit_voxels=" << beliefUpdateReport.hit_voxels
                  << " belief_promoted_voxels=" << beliefUpdateReport.promoted_voxels
                  << " belief_demoted_voxels=" << beliefUpdateReport.demoted_voxels
                  << " belief_restored_voxels=" << beliefUpdateReport.restored_voxels
                  << " belief_pending_voxels=" << beliefUpdateReport.pending_voxels
                  << " update_confirmed=" << beliefUpdateReport.appended_features
                  << " update_obsolete=" << beliefUpdateReport.obsolete_features
                  << " update_active_features=" << active
                  << " update_total_records=" << primaryUpdateMap->Size()
                  << " update_active_capacity=" << options.max_features
                  << " update_capacity_rejections=" << beliefUpdateReport.feature_update.capacity_rejections
                  << " update_local_capacity_rejections=" << beliefUpdateReport.feature_update.local_capacity_rejections
                  << " update_maximum_landmarks_per_voxel=" << fusionConfig.maximum_new_landmarks_per_voxel
                  << " update_restored_features=" << beliefUpdateReport.feature_update.restored_features
                  << " update_committed=" << (acceptedMaps > 0 ? 1 : 0)
                  << " update_latency_ms=" << updateMs << " query_elapsed_ms=" << queryMs
                  << " finalized_mapping_backends_idle=" << (finalizedMappingBackendsIdle ? 1 : 0)
                  << " gt_controls_update=0" << std::endl;
        return WriteRuntimePhases() && processed > 0;
    }

    std::vector<ORB_SLAM3::Map*> finalizedAtlasMaps;
    ORB_SLAM3::ExplorationSubmapFinalLandmarkVector finalizedLandmarks;
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, std::size_t>>
        finalizedLandmarkIndicesByMap;

    if (finalizedObservationCapture) {
        // The sidecar is captured online. Scan-end observations use the
        // finalized tracker poses and MapPoints after both mapping workers
        // have drained; legacy bridge diagnostics remain opt-in in the
        // independent-coordinate mode.
        ORB_SLAM3::FinalizedFramePoseVector finalizedPoses;
        if (independentCoordinateMode) {
            // Export and update must resolve the same committed local rows.
            const auto resolvedRows = ResolveIndependentLocalSlamRows(
                localSlamTrajectoryRows, slam, onlineLocalVioSegments);
            finalizedPoses.reserve(resolvedRows.size());
            for (const auto& row : resolvedRows) {
                ORB_SLAM3::FinalizedFramePose pose;
                pose.timestamp = row.timestamp;
                pose.map_id = row.map_id;
                pose.coordinate_revision = row.coordinate_revision;
                pose.camera_from_world = row.camera_from_local;
                pose.pose_valid = row.pose_valid && !row.pose_is_unverified_hold &&
                    row.camera_from_local.matrix().allFinite();
                pose.lost = !pose.pose_valid || row.tracking_state == 3 || row.tracking_state == 4;
                finalizedPoses.push_back(std::move(pose));
            }
        } else finalizedPoses = slam.GetFinalizedFramePoses();
        ORB_SLAM3::ExplorationSubmapFinalPoseVector finalizedExplorationPoses;
        finalizedExplorationPoses.reserve(finalizedPoses.size());
        for (const ORB_SLAM3::FinalizedFramePose& pose : finalizedPoses) {
            ORB_SLAM3::ExplorationSubmapFinalPose converted;
            converted.timestamp = pose.timestamp;
            converted.map_id = static_cast<uint64_t>(pose.map_id);
            converted.lost = pose.lost;
            converted.camera_from_world = pose.camera_from_world;
            finalizedExplorationPoses.push_back(std::move(converted));
        }
        const ORB_SLAM3::ExplorationSubmapReport explorationReport =
            explorationSubmap.Report();
        ORB_SLAM3::ExplorationSubmapBridgeResultVector bridgeResults;
        const bool runLegacyFinalizedBridgeAudit =
            !independentCoordinateMode ||
            !options.finalized_observations_output.empty() ||
            options.finalized_observation_update;
        if (runLegacyFinalizedBridgeAudit &&
            !explorationSubmap.EvaluateBridges(
                MakeGlobalAnchorConfig(options), finalizedExplorationPoses,
                &bridgeResults, &error)) {
            std::cerr << "[visual-localization] exploration bridge "
                         "evaluation failed: " << error << std::endl;
            return false;
        }
        // Rebuild observations from the finalized pose and MapPoint snapshots.
        // The result is an audit by default and becomes the primary update
        // input only with --finalized-observation-update.
        // The sidecar may contain frames from more than one Atlas map.  Build
        // a single ID-indexed snapshot from every live map so a valid frame is
        // not discarded merely because it is no longer the Atlas' current
        // map after recovery or a merge.
        finalizedAtlasMaps = slam.GetAllMaps();
        for (ORB_SLAM3::Map* finalizedMap : finalizedAtlasMaps) {
            if (!finalizedMap || finalizedMap->IsBad()) continue;
            const std::vector<ORB_SLAM3::MapPoint*> mapPoints =
                finalizedMap->GetAllMapPoints();
            finalizedLandmarks.reserve(finalizedLandmarks.size() + mapPoints.size());
            for (ORB_SLAM3::MapPoint* point : mapPoints) {
                if (!point || point->isBad() ||
                    point->GetMap() != finalizedMap ||
                    !point->GetWorldPos().allFinite()) {
                    continue;
                }
                ORB_SLAM3::ExplorationSubmapFinalLandmark landmark;
                landmark.id = static_cast<uint64_t>(point->mnId);
                landmark.position = point->GetWorldPos();
                landmark.observations = static_cast<uint32_t>(
                    std::max(0, point->Observations()));
                const std::size_t landmarkIndex = finalizedLandmarks.size();
                finalizedLandmarks.push_back(std::move(landmark));
                finalizedLandmarkIndicesByMap[finalizedMap->GetId()][
                    static_cast<uint64_t>(point->mnId)] = landmarkIndex;
            }
        }
        if ((postScanOnlyMapUpdateMode ||
             (queryUpdateEnabled && options.depth.empty())) &&
            beliefAdapter &&
            !finalizedAtlasMaps.empty()) {
            ORB_SLAM3::PostScanMapAlignmentAdapter::Config alignmentConfig;
            alignmentConfig.maximum_target_landmarks = 4096;
            // The tracker runs in a private local gauge, but its finalized
            // map is expected to describe the same room. Allow scale recovery
            // for map fusion while rejecting gross scale aliases.
            if (postScanOnlyMapUpdateMode) {
                alignmentConfig.minimum_nonmetric_scale = 0.5f;
                alignmentConfig.maximum_nonmetric_scale = 2.0f;
            }
            std::unordered_set<int> postScanRegisteredViewFrames;
            uint64_t nextPostScanSegmentId = 0;
            for (ORB_SLAM3::Map* localMap : finalizedAtlasMaps) {
                if (!localMap || localMap->IsBad()) continue;
                PostScanMapAlignmentRecord record;
                record.map_id = static_cast<uint64_t>(localMap->GetId());
                record.coordinate_revision =
                    localMap->GetCoordinateRevisionEpoch();
                // Local monocular/IMU maps may still carry uncertain scale.
                // Permit guarded Sim(3) only for scan-end observation
                // placement when this specific Atlas map has no audited
                // fixed-scale IMU solution. Never write this transform into
                // Tracker or the emitted local SLAM trajectory.
                const auto readyRevision =
                    fixedScaleImuReadyMapRevisions.find(record.map_id);
                const bool nativeMetricReady = independentCoordinateMode &&
                    localMap->isImuInitialized() && localMap->GetIniertialBA2();
                alignmentConfig.metric_alignment = nativeMetricReady ||
                    (fixedScaleImuBootstrap &&
                     readyRevision != fixedScaleImuReadyMapRevisions.end() &&
                     readyRevision->second == record.coordinate_revision);
                record.metric_alignment = alignmentConfig.metric_alignment;
                record.disjoint_track_holdout = independentCoordinateMode &&
                    !relaxedUpdateProfile;
                std::string alignmentError;
                ORB_SLAM3::PostScanLocalMapSnapshot::Config snapshotConfig;
                snapshotConfig.geometry = landmarkGeometryConfig;
                ORB_SLAM3::PostScanLocalMapSnapshot::LandmarkVector rawMeasurements;
                if (!ORB_SLAM3::PostScanLocalMapSnapshot::Capture(
                        localMap, &rawMeasurements, &alignmentError) ||
                    localMap->GetCoordinateRevisionEpoch() != record.coordinate_revision) {
                    record.result.diagnostics.rejection_reason =
                        "final local snapshot audit failed: " + alignmentError;
                    postScanMapAlignmentRecords.push_back(std::move(record));
                    continue;
                }
                const std::string unregisteredMapPcdPath =
                    (reportFile.parent_path() / fs::path(
                        "whole_scan_slam_atlas_map_" + std::to_string(record.map_id) +
                        "_unregistered.pcd")).string();
                ORB_SLAM3::MapUpdater wholeMapPcdExporter;
                if (!wholeMapPcdExporter.SaveMapToPCD(localMap, unregisteredMapPcdPath)) {
                    std::cerr << "[visual-localization] whole-map source PCD export failed: "
                              << unregisteredMapPcdPath << std::endl;
                }
                const auto& capturedCorrespondences =
                    postScanCorrespondencesByMap[record.map_id];
                const std::string capturePath = (reportFile.parent_path() /
                    fs::path("post_scan_local_map_" + std::to_string(record.map_id) + ".vmap")).string();
                if (!ORB_SLAM3::PostScanLocalMapSnapshot::SaveMeasurementsAtomic(
                        rawMeasurements, capturePath + ".measurements.csv", &error) ||
                    !ORB_SLAM3::PostScanTrackReconstruction::SaveCorrespondencesAtomic(
                        capturedCorrespondences, capturePath + ".captured_correspondences.csv", &error)) return false;
                ORB_SLAM3::PostScanTrackReconstruction::SegmentVector registrationSegments;
                if (independentCoordinateMode) {
                    ORB_SLAM3::PostScanTrackReconstruction::Config reconstructionConfig;
                    reconstructionConfig.map_id = record.map_id;
                    reconstructionConfig.final_coordinate_revision = record.coordinate_revision;
                    reconstructionConfig.orb_scale_factor = runtime.orb_scale_factor;
                    reconstructionConfig.snapshot_config = snapshotConfig;
                    reconstructionConfig.require_metric_frames = true;
                    // Expansion candidates may be weaker than registration
                    // anchors. They still need the downstream multiview audit
                    // and independent trusted-view validation for localization.
                    reconstructionConfig.maximum_position_sigma_m =
                        relaxedUpdateProfile ? 0.75f :
                            alignmentConfig.maximum_registration_source_position_sigma_m;
                    if (!ORB_SLAM3::PostScanTrackReconstruction::Build(
                            explorationSubmap.Frames(), finalizedPoses, rawMeasurements,
                            capturedCorrespondences, runtime.camera, reconstructionConfig,
                            &registrationSegments, &alignmentError)) {
                        record.result.diagnostics.rejection_reason =
                            "final track reconstruction failed: " + alignmentError;
                        postScanMapAlignmentRecords.push_back(std::move(record));
                        continue;
                    }
                } else {
                    ORB_SLAM3::PostScanTrackReconstruction::Segment segment;
                    segment.map_id = record.map_id;
                    segment.segment_id = record.map_id;
                    segment.first_frame_slot = 0;
                    segment.last_frame_slot = explorationSubmap.Size() == 0 ? 0 : explorationSubmap.Size() - 1;
                    segment.correspondences = capturedCorrespondences;
                    if (!ORB_SLAM3::PostScanLocalMapSnapshot::Build(
                            rawMeasurements, snapshotConfig, &segment.snapshot,
                            &segment.snapshot_report, &alignmentError)) {
                        segment.report.rejection_reason = "final local snapshot audit failed: " + alignmentError;
                    }
                    registrationSegments.push_back(std::move(segment));
                }
                if (localMap->GetCoordinateRevisionEpoch() != record.coordinate_revision) {
                    record.result.diagnostics.rejection_reason =
                        "local map revision changed during final reconstruction";
                    postScanMapAlignmentRecords.push_back(std::move(record));
                    continue;
                }
                if (independentCoordinateMode) {
                    for (auto& segment : registrationSegments) {
                        segment.segment_id = nextPostScanSegmentId++;
                        for (auto& match : segment.correspondences) match.segment_id = segment.segment_id;
                    }
                    if (!ORB_SLAM3::PostScanTrackReconstruction::SaveReportAtomic(
                            registrationSegments, capturePath + ".track_reconstruction.csv", &error)) return false;
                }
                std::unordered_map<uint64_t, std::string> segmentRejections;
                std::vector<ORB_SLAM3::PostScanMapAlignmentAdapter::LandmarkCorrespondence>
                    wholeMapCorrespondences;
                for (auto& segment : registrationSegments) {
                    if (!segment.report.rejection_reason.empty() ||
                        segment.snapshot.Empty()) {
                        segmentRejections[segment.segment_id] =
                            segment.report.rejection_reason.empty()
                                ? "no reliable multiview tracks in stable segment"
                                : segment.report.rejection_reason;
                        continue;
                    }
                    if (independentCoordinateMode && primaryUpdateIndex) {
                        ORB_SLAM3::PostScanPriorRematcher::Config rematchConfig;
                        rematchConfig.localization = localizerConfig;
                        rematchConfig.retrieval = MakeKeyframeIndexConfig(options);
                        rematchConfig.independent_image_support = true;
                        rematchConfig.minimum_independent_pose_inliers = 12;
                        rematchConfig.allow_sparse_independent_pose_support = true;
                        rematchConfig.maximum_registration_source_position_sigma_m = 0.40f;
                        ORB_SLAM3::PostScanPriorRematcher::Result rematched;
                        if (!ORB_SLAM3::PostScanPriorRematcher::Build(
                                segment, explorationSubmap.Frames(), finalizedPoses,
                                *primaryUpdateMap, *primaryUpdateIndex, runtime.camera,
                                rematchConfig, &rematched, &alignmentError)) {
                            segmentRejections[segment.segment_id] =
                                "final prior rematching failed: " + alignmentError;
                            continue;
                        }
                        const std::string rematchPath = capturePath + ".segment_" +
                            std::to_string(segment.segment_id) + ".rematch.csv";
                        if (!ORB_SLAM3::PostScanPriorRematcher::SaveReportAtomic(
                                rematched, rematchPath, &error)) return false;
                        std::vector<ORB_SLAM3::PostScanMapAlignmentAdapter::LandmarkCorrespondence>
                            trainingCaptured;
                        if (!ORB_SLAM3::PostScanPriorRematcher::FilterTrainingCorrespondences(
                                segment, segment.correspondences, &trainingCaptured, &error)) return false;
                        std::vector<ORB_SLAM3::PostScanMapAlignmentAdapter::LandmarkCorrespondence>
                            combined;
                        ORB_SLAM3::PostScanPriorRematcher::Merge(
                            trainingCaptured, rematched.correspondences, &combined);
                        segment.correspondences = std::move(combined);
                        std::cout << "[visual-localization] final prior rematching: segment="
                                  << segment.segment_id << " training_tracks="
                                  << rematched.input_training_tracks << " new_rows="
                                  << rematched.correspondences.size() << " combined_rows="
                                  << segment.correspondences.size() << std::endl;
                    }
                    wholeMapCorrespondences.insert(wholeMapCorrespondences.end(),
                        segment.correspondences.begin(), segment.correspondences.end());
                }

                ORB_SLAM3::VisualFeatureVector wholeMapFeatures;
                std::vector<uint64_t> wholeMapIds;
                std::unordered_map<uint64_t, std::size_t> wholeMapIndices;
                wholeMapFeatures.reserve(rawMeasurements.size());
                wholeMapIds.reserve(rawMeasurements.size());
                for (const auto& landmark : rawMeasurements) {
                    if (landmark.id == ORB_SLAM3::kInvalidVisualTrackId ||
                        !landmark.position.allFinite() || landmark.descriptor.empty() ||
                        landmark.descriptor.type() != CV_8U ||
                        landmark.descriptor.total() != 32 ||
                        wholeMapIndices.count(landmark.id) != 0) {
                        continue;
                    }
                    ORB_SLAM3::VisualFeature feature;
                    feature.position = landmark.position;
                    feature.descriptor = landmark.descriptor.reshape(1, 1).clone();
                    feature.descriptors.push_back(feature.descriptor.clone());
                    feature.observations = static_cast<uint32_t>(
                        std::min<std::size_t>(landmark.observations.size(),
                            std::numeric_limits<uint32_t>::max()));
                    feature.successful_matches = feature.observations;
                    feature.source_count = feature.observations > 0 ? 1u : 0u;
                    const std::size_t featureIndex = wholeMapFeatures.size();
                    wholeMapFeatures.push_back(std::move(feature));
                    wholeMapIds.push_back(landmark.id);
                    wholeMapIndices.emplace(landmark.id, featureIndex);
                }
                for (const auto& segment : registrationSegments) {
                    for (std::size_t index = 0; index < segment.snapshot.Size(); ++index) {
                        const uint64_t id = segment.snapshot.TransientMapPointIds()[index];
                        const auto fullIndex = wholeMapIndices.find(id);
                        if (fullIndex == wholeMapIndices.end()) continue;
                        const auto& reconstructed = segment.snapshot.Features()[index];
                        auto& source = wholeMapFeatures[fullIndex->second];
                        if (!std::isfinite(reconstructed.triangulation_position_sigma_m) ||
                            reconstructed.triangulation_position_sigma_m <= 0.0f ||
                            reconstructed.triangulation_position_sigma_m >
                                alignmentConfig.maximum_registration_source_position_sigma_m ||
                            (source.position - reconstructed.position).norm() >
                                alignmentConfig.correspondence_inlier_distance_m) {
                            continue;
                        }
                        if (source.triangulation_position_sigma_m < 0.0f ||
                            reconstructed.triangulation_position_sigma_m <
                                source.triangulation_position_sigma_m) {
                            source.triangulation_position_sigma_m =
                                reconstructed.triangulation_position_sigma_m;
                        }
                    }
                }
                ORB_SLAM3::VisualFeatureMap wholeMapSnapshot;
                if (wholeMapFeatures.empty() ||
                    !wholeMapSnapshot.SetFeatures(std::move(wholeMapFeatures),
                                                  std::move(wholeMapIds), &alignmentError)) {
                    record.result.diagnostics.rejection_reason =
                        "whole-map SLAM point cloud is unusable: " + alignmentError;
                    postScanMapAlignmentRecords.push_back(std::move(record));
                    continue;
                }
                alignmentConfig.expected_coordinate_revision = record.coordinate_revision;
                alignmentConfig.expected_map_id = record.map_id;
                alignmentConfig.expected_segment_id =
                    std::numeric_limits<uint64_t>::max();
                alignmentConfig.whole_map_registration = true;
                alignmentConfig.whole_map_full_cloud_icp = record.metric_alignment;
                alignmentConfig.force_trusted_correspondences = independentCoordinateMode;
                alignmentConfig.require_correspondence_quality = independentCoordinateMode;
                alignmentConfig.validate_disjoint_track_holdout = independentCoordinateMode;
                alignmentConfig.maximum_source_position_sigma_m = 0.15f;
                alignmentConfig.maximum_registration_source_position_sigma_m = 0.40f;
                alignmentConfig.maximum_fusion_source_position_sigma_m = 0.15f;
                if (relaxedUpdateProfile) alignmentConfig.ApplyRelaxedUpdateProfile();
                const std::string wholeMapSnapshotPath = capturePath;
                if (!wholeMapSnapshot.SaveAtomic(wholeMapSnapshotPath, runtime.camera, &error)) return false;
                std::ofstream wholeMapIdsFile(wholeMapSnapshotPath + ".ids.csv");
                if (!wholeMapIdsFile) {
                    error = "cannot save whole-map registration identities";
                    return false;
                }
                wholeMapIdsFile << "feature_index,local_track_id\n";
                for (std::size_t index = 0;
                     index < wholeMapSnapshot.TransientMapPointIds().size(); ++index) {
                    wholeMapIdsFile << index << ","
                                    << wholeMapSnapshot.TransientMapPointIds()[index] << "\n";
                }
                wholeMapIdsFile.flush();
                const bool wholeMapIdsWritten = wholeMapIdsFile.good();
                wholeMapIdsFile.close();
                if (!wholeMapIdsWritten || !wholeMapIdsFile.good()) {
                    error = "failed writing whole-map registration identities";
                    return false;
                }
                if (!ORB_SLAM3::PostScanTrackReconstruction::SaveCorrespondencesAtomic(
                        wholeMapCorrespondences,
                        wholeMapSnapshotPath + ".correspondences.csv", &error)) return false;

                ORB_SLAM3::PostScanMapAlignmentAdapter wholeMapAdapter(alignmentConfig);
                ORB_SLAM3::PostScanMapAlignmentAdapter::Result wholeMapResult;
                const bool wholeMapAccepted = wholeMapAdapter.Align(
                    wholeMapSnapshot, *primaryUpdateMap, beliefAdapter->Belief(),
                    wholeMapCorrespondences, &wholeMapResult, &alignmentError);
                if (!ORB_SLAM3::PostScanTrackReconstruction::SaveCorrespondencesAtomic(
                        wholeMapResult.verified_correspondences,
                        wholeMapSnapshotPath + ".verified_correspondences.csv", &error)) return false;
                ORB_SLAM3::PostScanAlignmentUncertainty::Result wholeMapUncertainty;
                const bool wholeMapUncertaintyAvailable =
                    wholeMapAccepted && postScanOnlyMapUpdateMode &&
                    (!record.metric_alignment ||
                     ORB_SLAM3::PostScanAlignmentUncertainty::Estimate(
                         wholeMapSnapshot, *primaryUpdateMap,
                         wholeMapResult.verified_correspondences,
                         wholeMapResult.verified_local_track_ids,
                         wholeMapResult.map_from_local,
                         &wholeMapUncertainty, &alignmentError));
                if (wholeMapAccepted && postScanOnlyMapUpdateMode &&
                    !wholeMapUncertaintyAvailable) {
                    const bool fullCloudUncertaintyFallback =
                        relaxedUpdateProfile && record.metric_alignment &&
                        wholeMapResult.diagnostics.whole_map_full_cloud_icp_accepted;
                    if (!fullCloudUncertaintyFallback) {
                        wholeMapResult.diagnostics.accepted = false;
                        wholeMapResult.diagnostics.rejection_reason = record.metric_alignment
                            ? "scan-end alignment uncertainty unavailable: " + alignmentError
                            : "scan-end map lacks an initialized metric IMU gauge";
                    } else {
                        // Full-cloud ICP already validates a rigid transform,
                        // fitness, overlap and trusted correspondence support.
                        // When the sparse identity subset is too small for a
                        // 6-DoF posterior, keep the result and let downstream
                        // observation building use its scalar ICP residual as
                        // the conservative uncertainty fallback.
                        alignmentError.clear();
                        std::cout << "[visual-localization] whole-map ICP uncertainty "
                                     "posterior unavailable; using scalar fitness fallback"
                                  << std::endl;
                    }
                }
                if (wholeMapResult.diagnostics.accepted) {
                    const std::string registeredMapPcdPath =
                        (reportFile.parent_path() / fs::path(
                            "whole_scan_slam_atlas_map_" + std::to_string(record.map_id) +
                            "_registered_to_prior.pcd")).string();
                    const Eigen::Matrix4f priorFromWholeMap =
                        wholeMapResult.map_from_local;
                    if (!wholeMapPcdExporter.SaveMapToPCD(
                            localMap, registeredMapPcdPath,
                            [priorFromWholeMap](ORB_SLAM3::MapPoint* point) {
                                return ORB_SLAM3::MapUpdater::TransformPoint(
                                    point->GetWorldPos(), priorFromWholeMap);
                            })) {
                        std::cerr << "[visual-localization] registered whole-map PCD export failed: "
                                  << registeredMapPcdPath << std::endl;
                    }
                }
                PostScanMapAlignmentRecord mapRecord = record;
                mapRecord.whole_map_registration = true;
                mapRecord.input_correspondences = wholeMapCorrespondences.size();
                mapRecord.result = wholeMapResult;
                mapRecord.alignment_uncertainty = wholeMapUncertainty;
                std::cout << "[visual-localization] whole-map registration: map="
                          << record.map_id << " source_landmarks="
                          << wholeMapSnapshot.Size() << " correspondences="
                          << wholeMapCorrespondences.size() << " accepted="
                          << (wholeMapResult.diagnostics.accepted ? 1 : 0)
                          << " inliers="
                          << wholeMapResult.diagnostics.registration.ransacInliers
                          << " scale=" << wholeMapResult.diagnostics.transform_scale
                          << " full_cloud_icp="
                          << (wholeMapResult.diagnostics.whole_map_full_cloud_icp_accepted ? 1 : 0)
                          << " full_cloud_fitness_m2="
                          << wholeMapResult.diagnostics.whole_map_full_cloud_fitness_m2
                          << " full_cloud_overlap="
                          << wholeMapResult.diagnostics.whole_map_full_cloud_source_overlap
                          << (wholeMapResult.diagnostics.rejection_reason.empty()
                                  ? std::string()
                                  : " reason=" + wholeMapResult.diagnostics.rejection_reason)
                          << std::endl;
                for (auto& segment : registrationSegments) {
                record = mapRecord;
                record.segment_id = segment.segment_id;
                record.capture_coordinate_revision = segment.capture_coordinate_revision;
                record.recovery_epoch = segment.recovery_epoch;
                record.first_frame_index = segment.first_frame_index;
                record.last_frame_index = segment.last_frame_index;
                record.snapshot = segment.snapshot_report;
                auto& localSnapshot = segment.snapshot;
                const auto& correspondenceInputs = segment.correspondences;
                record.input_correspondences = independentCoordinateMode
                    ? segment.report.input_correspondences : correspondenceInputs.size();
                const auto segmentRejection = segmentRejections.find(segment.segment_id);
                if (segmentRejection != segmentRejections.end()) {
                    record.segment_processing_rejection = segmentRejection->second;
                    postScanMapAlignmentRecords.push_back(std::move(record));
                    continue;
                }
                if (!segment.report.rejection_reason.empty() || localSnapshot.Size() == 0) {
                    record.segment_processing_rejection = segment.report.rejection_reason.empty()
                        ? "no reliable multiview tracks in stable segment" : segment.report.rejection_reason;
                    postScanMapAlignmentRecords.push_back(std::move(record));
                    continue;
                }
                const std::string snapshotPath = independentCoordinateMode
                    ? (reportFile.parent_path() / fs::path("post_scan_local_map_" +
                        std::to_string(record.map_id) + "_segment_" + std::to_string(record.segment_id) + ".vmap")).string()
                    : capturePath + ".segment_" + std::to_string(record.segment_id) + ".vmap";
                // Segment snapshots remain observation-audit artifacts. The
                // whole Atlas snapshot above is the sole registration source.
                if (!localSnapshot.SaveAtomic(snapshotPath, runtime.camera, &error)) return false;
                std::ofstream ids(snapshotPath + ".ids.csv");
                if (!ids) { error = "cannot save final local map registration identities"; return false; }
                ids << "feature_index,local_track_id\n";
                for (std::size_t i = 0; i < localSnapshot.TransientMapPointIds().size(); ++i)
                    ids << i << "," << localSnapshot.TransientMapPointIds()[i] << "\n";
                ids.flush();
                const bool idsWritten = ids.good();
                ids.close();
                if (!idsWritten || !ids.good()) {
                    error = "failed writing final local map registration identities";
                    return false;
                }
                if (!ORB_SLAM3::PostScanTrackReconstruction::SaveCorrespondencesAtomic(
                        correspondenceInputs, snapshotPath + ".correspondences.csv", &error)) return false;
                // Replace only the update snapshot. Tracker and the local
                // output trajectory retain their committed online solution.
                std::unordered_map<uint64_t, std::size_t> updateIndices;
                ORB_SLAM3::ExplorationSubmapFinalLandmarkVector segmentLandmarks;
                std::unordered_map<uint64_t, float> snapshotUncertainties;
                for (std::size_t i = 0; i < localSnapshot.Size(); ++i) {
                    const auto id = localSnapshot.TransientMapPointIds()[i];
                    const auto& feature = localSnapshot.Features()[i];
                    ORB_SLAM3::ExplorationSubmapFinalLandmark landmark;
                    landmark.id = id;
                    landmark.position = feature.position;
                    landmark.observations = feature.observations;
                    updateIndices[id] = segmentLandmarks.size();
                    segmentLandmarks.push_back(std::move(landmark));
                    snapshotUncertainties[id] = feature.triangulation_position_sigma_m;
                }
                std::cout << "[visual-localization] final local map snapshot: map="
                          << record.map_id << " input=" << record.snapshot.input_landmarks
                          << " accepted=" << localSnapshot.Size()
                          << " refined=" << record.snapshot.refined_landmarks
                          << " reprojection_p95=" << record.snapshot.output_normalized_reprojection_p95
                          << " segment_matches=" << correspondenceInputs.size()
                          << " whole_map_transform="
                          << (record.result.diagnostics.accepted ? "accepted" : "rejected")
                          << std::endl;
                if (!record.result.diagnostics.accepted) {
                    postScanMapAlignmentRecords.push_back(std::move(record));
                    continue;
                }
                const float alignmentUncertainty = record.alignment_uncertainty.valid
                    ? static_cast<float>(record.alignment_uncertainty.PositionSigma(
                        record.alignment_uncertainty.map_centroid))
                    : std::sqrt(std::max(0.0f,
                        record.result.diagnostics.registration.selectedIcpFitness));
                const std::size_t viewsBeforeBuild = beliefViews.size();
                const std::size_t observationsBeforeBuild =
                    postScanMapObservations.size();
                const std::unordered_set<int> registeredFramesBeforeBuild =
                    postScanRegisteredViewFrames;
                ORB_SLAM3::ExplorationSubmapFrameVector segmentFrames;
                for (std::size_t slot = segment.first_frame_slot;
                     slot <= segment.last_frame_slot && slot < explorationSubmap.Size(); ++slot)
                    segmentFrames.push_back(explorationSubmap.Frames()[slot]);
                if (independentCoordinateMode) {
                    // Recovered tracks may no longer occur in the bounded
                    // online observation cache. Use their archived pixels,
                    // with the same final geometry audited for this segment.
                    for (auto& frame : segmentFrames) {
                        frame.observations.clear();
                        std::unordered_map<uint64_t, std::size_t> occurrences;
                        for (const auto& feature : frame.features) ++occurrences[feature.track_id];
                        for (const auto& feature : frame.features) {
                            const auto index = updateIndices.find(feature.track_id);
                            if (index == updateIndices.end() || occurrences[feature.track_id] != 1 ||
                                feature.octave < 0 || !feature.pixel.allFinite() || feature.descriptor.empty()) continue;
                            const auto& landmark = segmentLandmarks[index->second];
                            ORB_SLAM3::LocalVisualFeatureObservation observation;
                            observation.local_position = landmark.position;
                            observation.pixel = feature.pixel;
                            observation.descriptor = feature.descriptor.clone();
                            observation.frame_index = frame.frame_index;
                            observation.timestamp = frame.timestamp;
                            observation.source_id = lifecycleSourceId;
                            observation.track_id = feature.track_id;
                            observation.triangulation_observations = landmark.observations;
                            observation.local_position_uncertainty_m = snapshotUncertainties.at(feature.track_id);
                            observation.geometry_source = ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
                            frame.observations.push_back(std::move(observation));
                        }
                    }
                }
                PostScanObservationBuildReport buildReport;
                if (!BuildPostScanMapObservations(
                        record.map_id, record.coordinate_revision, record.segment_id,
                        independentCoordinateMode || !postScanOnlyMapUpdateMode,
                        segmentFrames,
                        finalizedPoses, segmentLandmarks,
                        updateIndices,
                        record.result.map_from_local,
                        alignmentUncertainty,
                        record.alignment_uncertainty.valid ? &record.alignment_uncertainty : nullptr,
                        runtime.camera, runtime.orb_scale_factor,
                        lifecycleSourceId, options.minimum_update_frame_gap,
                        record.result.verified_local_track_ids, snapshotUncertainties,
                        beliefViewFrameIndices,
                        &postScanRegisteredViewFrames, &beliefViews,
                        &postScanMapObservations, &buildReport, &error,
                        relaxedUpdateProfile,
                        record.metric_alignment && record.result.diagnostics.accepted &&
                            record.result.diagnostics.whole_map_full_cloud_icp_accepted)) {
                    std::cerr << "[visual-localization] aligned map "
                              << record.map_id
                              << " observation conversion skipped: "
                              << error << std::endl;
                    beliefViews.resize(viewsBeforeBuild);
                    postScanMapObservations.resize(observationsBeforeBuild);
                    postScanRegisteredViewFrames = registeredFramesBeforeBuild;
                    record.result.diagnostics.accepted = false;
                    record.result.diagnostics.rejection_reason =
                        "post-scan observation conversion failed";
                    postScanMapAlignmentRecords.push_back(std::move(record));
                    continue;
                }
                record.usable_frames = buildReport.usable_frames;
                record.supported_frames = buildReport.supported_frames;
                record.unsupported_frames = buildReport.unsupported_frames;
                record.reprojection_rejected = buildReport.reprojection_rejected;
                record.candidate_observations =
                    buildReport.candidate_observations;
                if (record.candidate_observations == 0) {
                    // Views are negative map evidence in the legacy belief
                    // merger. A map with no finalized metric observations is
                    // rejected as an update source, so discard its views too;
                    // otherwise another map could pass the global audit and
                    // let this rejected map demote prior landmarks.
                    beliefViews.resize(viewsBeforeBuild);
                    postScanMapObservations.resize(observationsBeforeBuild);
                    postScanRegisteredViewFrames = registeredFramesBeforeBuild;
                    buildReport.output_views = 0;
                    record.result.diagnostics.accepted = false;
                    record.result.diagnostics.rejection_reason =
                        "aligned map has no usable finalized observations";
                }
                if (record.result.diagnostics.accepted) {
                    // Old-map PnP anchors are independent of the scan's local
                    // triangulation. Do not discard their reference support
                    // merely because a local point failed the fusion gate.
                    for (const auto& view : postScanTrustedViewsByMap[record.map_id]) {
                        if (view.verified_reference_landmarks >= 6)
                            postScanTrustedViews.push_back(view);
                    }
                }
                std::cout << "[visual-localization] post-scan map "
                          << record.map_id
                          << (record.result.diagnostics.accepted
                                  ? " accepted: usable_frames="
                                  : " rejected: usable_frames=")
                          << record.usable_frames << " supported_frames=" << record.supported_frames
                          << " unsupported_frames=" << record.unsupported_frames
                          << " candidate_observations="
                          << record.candidate_observations << " views_added="
                          << buildReport.output_views << " scale="
                          << record.result.diagnostics.transform_scale
                          << " fusion_tracks="
                          << record.result.diagnostics.fusion_eligible_tracks
                          << " fusion_rows="
                          << record.result.diagnostics.fusion_eligible_correspondences
                          << " inliers="
                          << record.result.diagnostics.registration.ransacInliers
                          << " overlap="
                          << record.result.diagnostics.registration.
                                 selectedVoxelOverlap
                          << " icp_fitness="
                          << record.result.diagnostics.registration.
                                 selectedIcpFitness
                          << (record.result.diagnostics.accepted
                                  ? std::string()
                                  : " reason=" +
                                        record.result.diagnostics.rejection_reason)
                          << std::endl;
                postScanMapAlignmentRecords.push_back(std::move(record));
                }
            }
        }
        ORB_SLAM3::ExplorationSubmapObservationReport observationReport;
        if (runLegacyFinalizedBridgeAudit &&
            !explorationSubmap.BuildFinalizedObservations(
                MakeGlobalAnchorConfig(options), finalizedExplorationPoses,
                finalizedLandmarks, &finalizedExplorationObservations,
                &observationReport, &error)) {
            std::cerr << "[visual-localization] finalized exploration "
                         "observation audit failed: " << error << std::endl;
            return false;
        }
        if (fixedScaleImuBootstrap) {
            const std::size_t beforeAudit = finalizedExplorationObservations.size();
            finalizedExplorationObservations.erase(
                std::remove_if(finalizedExplorationObservations.begin(),
                    finalizedExplorationObservations.end(),
                    [&fixedScaleAuditedFrames](const ORB_SLAM3::VisualFeatureObservation& observation) {
                        return fixedScaleAuditedFrames.count(observation.frame_index) == 0;
                    }),
                finalizedExplorationObservations.end());
            std::cout << "[visual-localization] finalized fixed-scale state audit: "
                      << "accepted_observations=" << finalizedExplorationObservations.size()
                      << " rejected_observations="
                      << beforeAudit - finalizedExplorationObservations.size()
                      << " eligible_frames=" << fixedScaleAuditedFrames.size()
                      << std::endl;
            observationReport.output_observations =
                finalizedExplorationObservations.size();
        }
        finalizedExplorationObservationReport = observationReport;
        if (!options.exploration_submap_output.empty() &&
            !explorationSubmap.SaveAtomic(
                options.exploration_submap_output, &error)) {
            std::cerr << "[visual-localization] exploration submap save "
                         "failed: " << error << std::endl;
            return false;
        }

        // Run posterior submap registration while the finalized sidecar and
        // reference map are both available. In independent-coordinate mode
        // this registration exists only to construct candidate persistent-map
        // update observations; it is not the SLAM trajectory.
        ORB_SLAM3::RetroactiveSubmapConfig retroactiveConfig;
        // Inertial initialization does not guarantee exact metric scale.
        // Keep posterior metric Sim(3) fits within the same configured
        // scale/residual bounds as the online bridge.
        retroactiveConfig.metric_minimum_scale = options.anchor_minimum_scale;
        retroactiveConfig.metric_maximum_scale = options.anchor_maximum_scale;
        retroactiveConfig.metric_maximum_rmse_m =
            options.anchor_maximum_similarity_rmse_m;
        retroactiveConfig.historical_relocalization.metric_minimum_scale =
            options.anchor_minimum_scale;
        retroactiveConfig.historical_relocalization.metric_maximum_scale =
            options.anchor_maximum_scale;
        retroactiveConfig.historical_relocalization.metric_maximum_rmse_m =
            options.anchor_maximum_similarity_rmse_m;
        if (!independentCoordinateMode) {
            if (!ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                    explorationSubmap, retroactiveConfig,
                    &retroactiveRegistration, &featureMap, &error,
                    &runtime.camera,
                    keyframeIndexLoaded ? &keyframeIndex : nullptr)) {
                std::cerr << "[visual-localization] retroactive submap "
                             "registration failed: " << error << std::endl;
                return false;
            }
            retroactiveRegistrationAvailable = true;
            if (!ORB_SLAM3::RetroactiveSubmapRegistration::
                    BuildRetroactiveObservations(
                        explorationSubmap, retroactiveRegistration,
                        &retroactiveObservations,
                        &retroactiveObservationReport, false, &error)) {
                std::cerr << "[visual-localization] retroactive observation "
                             "conversion failed: " << error << std::endl;
                return false;
            }
        }
        // Feed map-registered historical frames into the legacy belief
        // merger's view-based miss audit as well as its positive feature
        // observations. Only frames that the posterior registration marked
        // reliable and that were not already eligible for the online update
        // are added here; this keeps speculative/unresolved segments out of
        // persistent-map evidence and avoids duplicating online matched views.
        if (queryUpdateEnabled && beliefAdapter && options.depth.empty() &&
            retroactiveRegistration.poses.size() >=
                explorationSubmap.Frames().size()) {
            int lastRetroactiveViewFrame = -1;
            const int viewFrameGap = std::max(
                1, options.minimum_update_frame_gap);
            const ORB_SLAM3::ExplorationSubmapFrameVector& archivedFrames =
                explorationSubmap.Frames();
            for (std::size_t slot = 0; slot < archivedFrames.size(); ++slot) {
                const ORB_SLAM3::ExplorationSubmapFrame& frame =
                    archivedFrames[slot];
                const ORB_SLAM3::RetroactiveFramePose& pose =
                    retroactiveRegistration.poses[slot];
                const bool posteriorPoseAudited =
                    pose.reason == "retroactive_registration" ||
                    (pose.reason == "historical_pnp_anchor" &&
                     pose.historical_pnp_consensus);
                if (!pose.resolved || !pose.map_from_local.IsFinite() ||
                    !frame.metric_ready || frame.bridge_stable ||
                    frame.map_update_eligible || !posteriorPoseAudited ||
                    frame.frame_index < 0 ||
                    (lastRetroactiveViewFrame >= 0 &&
                     frame.frame_index - lastRetroactiveViewFrame <
                         viewFrameGap) ||
                    !pose.camera_from_map.matrix().allFinite()) {
                    continue;
                }

                std::vector<cv::KeyPoint> keypoints;
                std::vector<cv::Mat> descriptorRows;
                keypoints.reserve(frame.features.size());
                descriptorRows.reserve(frame.features.size());
                for (const ORB_SLAM3::ExplorationSubmapFeature& feature :
                     frame.features) {
                    if (!feature.pixel.allFinite() || feature.descriptor.empty() ||
                        feature.descriptor.type() != CV_8U ||
                        feature.descriptor.total() != 32) {
                        continue;
                    }
                    cv::KeyPoint keypoint;
                    keypoint.pt = cv::Point2f(feature.pixel.x(),
                                              feature.pixel.y());
                    keypoint.octave = std::max(0, feature.octave);
                    keypoints.push_back(keypoint);
                    descriptorRows.push_back(
                        feature.descriptor.reshape(1, 1).clone());
                }
                if (keypoints.empty()) continue;
                cv::Mat descriptors(static_cast<int>(descriptorRows.size()),
                                    32, CV_8U);
                for (std::size_t index = 0; index < descriptorRows.size();
                     ++index) {
                    descriptorRows[index].copyTo(
                        descriptors.row(static_cast<int>(index)));
                }
                ORB_SLAM3::ObservationDelta::KeyFrameView view;
                if (!ORB_SLAM3::FeatureMapBeliefAdapter::MakeView(
                        runtime.camera, pose.camera_from_map.matrix(),
                        keypoints, descriptors, &view)) {
                    continue;
                }
                beliefViews.push_back(std::move(view));
                beliefViewFrameIndices.insert(frame.frame_index);
                lastRetroactiveViewFrame = frame.frame_index;
                ++retroactiveBeliefViewsAdded;
            }
        }
        if (!independentCoordinateMode) {
            const std::string retroactivePath =
                options.exploration_submap_output.empty()
                    ? (reportFile.parent_path() /
                       fs::path(reportFile.stem().string() +
                                "_retroactive.csv")).string()
                    : options.exploration_submap_output + ".retroactive.csv";
            if (!WriteRetroactiveSubmapRegistration(
                    retroactivePath, retroactiveRegistration, &error)) {
                std::cerr << "[visual-localization] retroactive registration "
                             "CSV failed: " << error << std::endl;
                return false;
            }
            const std::string globalTrajectoryPath =
                options.exploration_submap_output.empty()
                    ? (reportFile.parent_path() /
                       fs::path(reportFile.stem().string() +
                                "_global_optimized.csv")).string()
                    : options.exploration_submap_output + ".global_optimized.csv";
            if (!WriteRetroactiveGlobalTrajectory(
                    globalTrajectoryPath, explorationSubmap,
                    retroactiveRegistration, &error)) {
                std::cerr << "[visual-localization] retroactive global "
                             "trajectory CSV failed: " << error << std::endl;
                return false;
            }
        }
        std::cout << "[visual-localization] retroactive submap registration: "
                  << "segments=" << retroactiveRegistration.report.segments
                  << " anchored=" << retroactiveRegistration.report.anchored_segments
                  << " propagated=" << retroactiveRegistration.report.propagated_segments
                  << " cycle_rejected="
                  << retroactiveRegistration.report.cycle_rejected_segments
                  << " temporal_bridged="
                  << retroactiveRegistration.report.temporal_bridged_segments
                  << " temporal_bridge_rejected="
                  << retroactiveRegistration.report.temporal_bridge_rejected
                  << " historical_accepted="
                  << retroactiveRegistration.report.historical_accepted
                  << " historical_tentative="
                  << retroactiveRegistration.report.historical_tentative
                  << " historical_tentative_confirmed="
                  << retroactiveRegistration.report
                         .historical_tentative_confirmed
                  << " historical_tentative_segment_confirmed="
                  << retroactiveRegistration.report
                         .historical_tentative_segment_confirmed
                  << " historical_anchored_segments="
                  << retroactiveRegistration.report.historical_anchored_segments
                  << " resolved_frames=" << retroactiveRegistration.report.resolved_frames
                  << " unresolved_frames=" << retroactiveRegistration.report.unresolved_frames
                  << " converted_observations="
                  << retroactiveObservationReport.output_observations
                  << " retroactive_audited_frames="
                  << retroactiveObservationReport.retroactive_audited_frames
                  << " skipped_ineligible_frames="
                  << retroactiveObservationReport.skipped_ineligible_frames
                  << " skipped_unreliable_resolved_frames="
                  << retroactiveObservationReport
                         .skipped_unreliable_resolved_frames
                  << " graph_applied="
                  << (retroactiveRegistration.report.global_pose_graph_applied ? 1 : 0)
                  << " graph_nodes="
                  << retroactiveRegistration.report.global_pose_graph_nodes
                  << " graph_edges="
                  << retroactiveRegistration.report.global_pose_graph_edges
                  << " graph_anchors="
                  << retroactiveRegistration.report.global_pose_graph_anchors
                  << " graph_rmse_before="
                  << retroactiveRegistration.report.global_pose_graph_rmse_before
                  << " graph_rmse_after="
                  << retroactiveRegistration.report.global_pose_graph_rmse_after
                  << " frame_motion_applied="
                  << (retroactiveRegistration.report.frame_motion_refinement_applied ? 1 : 0)
                  << " frame_motion_iterations="
                  << retroactiveRegistration.report.frame_motion_refinement_iterations
                  << " frame_motion_nodes="
                  << retroactiveRegistration.report.frame_motion_refinement_nodes
                  << " frame_motion_edges="
                  << retroactiveRegistration.report.frame_motion_refinement_edges
                  << " frame_motion_anchors="
                  << retroactiveRegistration.report.frame_motion_refinement_anchors
                  << " frame_motion_rmse_before="
                  << retroactiveRegistration.report.frame_motion_rmse_before
                  << " frame_motion_rmse_after="
                  << retroactiveRegistration.report.frame_motion_rmse_after
                  << " frame_motion_windows="
                  << retroactiveRegistration.report.frame_motion_refinement_windows
                  << " frame_motion_windows_applied="
                  << retroactiveRegistration.report.frame_motion_refinement_windows_applied
                  << " frame_motion_windows_rejected="
                  << retroactiveRegistration.report.frame_motion_refinement_windows_rejected
                  << " frame_motion_supported_nodes="
                  << retroactiveRegistration.report.frame_motion_refinement_supported_nodes
                  << std::endl;
        std::cout << "[visual-localization] finalized exploration audit: "
                  << (options.exploration_submap_output.empty()
                          ? "no-sidecar" : options.exploration_submap_output)
                  << " frames=" << explorationReport.frames
                  << " pose_valid=" << explorationReport.pose_valid_frames
                  << " anchored=" << explorationReport.anchored_frames
                  << " features=" << explorationReport.features
                  << " observations=" << explorationReport.observations
                  << " imu_samples=" << explorationReport.imu_samples
                  << " bridge_groups=" << bridgeResults.size();
        std::size_t validBridgeGroups = 0;
        std::size_t stableBridgeGroups = 0;
        std::size_t bridgeAnchorFrames = 0;
        std::size_t finalizedPoseMatches = 0;
        std::size_t finalizedPoseMisses = 0;
        std::size_t finalizedPoseLost = 0;
        std::size_t finalizedPoseWrongMap = 0;
        for (const ORB_SLAM3::ExplorationSubmapBridgeResult& bridgeResult :
             bridgeResults) {
            validBridgeGroups += bridgeResult.valid ? 1u : 0u;
            stableBridgeGroups += bridgeResult.stable ? 1u : 0u;
            bridgeAnchorFrames += bridgeResult.anchor_frames;
            finalizedPoseMatches += bridgeResult.finalized_pose_matches;
            finalizedPoseMisses += bridgeResult.finalized_pose_misses;
            finalizedPoseLost += bridgeResult.finalized_pose_lost;
            finalizedPoseWrongMap += bridgeResult.finalized_pose_wrong_map;
        }
        std::cout << " valid_bridge_groups=" << validBridgeGroups
                  << " stable_bridge_groups=" << stableBridgeGroups
                  << " bridge_anchor_frames=" << bridgeAnchorFrames
                  << " finalized_pose_matches=" << finalizedPoseMatches
                  << " finalized_pose_misses=" << finalizedPoseMisses
                  << " finalized_pose_lost=" << finalizedPoseLost
                  << " finalized_pose_wrong_map=" << finalizedPoseWrongMap
                  << " finalized_observations_input="
                  << observationReport.input_observations
                  << " finalized_observations_output="
                  << observationReport.output_observations
                  << " finalized_observations_missing_landmark="
                  << observationReport.missing_final_landmarks
                  << " finalized_observations_rejected_geometry="
                  << observationReport.rejected_geometry
                  << std::endl;
        if (!options.finalized_observations_output.empty() &&
            !WriteFinalizedObservationDiagnostics(
                options.finalized_observations_output,
                finalizedExplorationObservations, observationReport, &error)) {
            std::cerr << "[visual-localization] finalized observation CSV "
                         "failed: " << error << std::endl;
            return false;
        }
    }

    if (deterministicBarrierFailed) {
        std::cerr << "[visual-localization] deterministic-step query aborted; "
                     "no map update will be committed"
                  << std::endl;
        return false;
    }

    FinalizedReplayInput finalizedReplayInput;
    std::unique_ptr<ORB_SLAM3::SessionSubmapAccumulator>
        finalizedSessionSubmaps;
    std::unique_ptr<ORB_SLAM3::SessionSubmapAccumulator>
        finalizedAlternateSessionSubmaps;
    std::unique_ptr<ORB_SLAM3::SessionSubmapAccumulator>
        finalizedSimilaritySessionSubmaps;
    if (finalizedBridgeReplayEnabled) {
        if (!CaptureFinalizedReplayInput(
                slam, slam.GetCurrentMap(), landmarkGeometryConfig,
                &finalizedReplayInput, &error)) {
            std::cerr << "[visual-localization] finalized update snapshot failed: "
                      << error << std::endl;
            return false;
        }
        finalizedSessionSubmaps.reset(
            new ORB_SLAM3::SessionSubmapAccumulator(sessionSubmapConfig));
        if (alternateSessionSubmaps) {
            ORB_SLAM3::SessionSubmapConfig alternateConfig =
                sessionSubmapConfig;
            alternateConfig.local_anchor_refinement =
                !sessionSubmapConfig.local_anchor_refinement;
            alternateConfig.local_anchor_pose_graph =
                alternateConfig.local_anchor_refinement &&
                sessionSubmapConfig.local_anchor_pose_graph;
            finalizedAlternateSessionSubmaps.reset(
                new ORB_SLAM3::SessionSubmapAccumulator(alternateConfig));
        }
        ORB_SLAM3::GlobalAnchorConfig finalizedAnchorConfig =
            MakeGlobalAnchorConfig(options);
        finalizedAnchorConfig.use_similarity_scale_fit =
            options.finalized_similarity_bridge;
        finalizedReplayReport.local_mapping_idle =
            finalizedLocalMappingIdle;
        finalizedReplayReport.local_mapping_remaining_keyframes =
            finalizedLocalMappingRemainingKeyframes;
        finalizedReplayReport.local_mapping_wait_ms =
            finalizedLocalMappingWaitMs;
        if (!ReplayFinalizedUpdate(
                finalizedReplayInput, deferredUpdateFrames,
                finalizedAnchorConfig,
                finalizedSessionSubmaps.get(),
                finalizedAlternateSessionSubmaps.get(),
                &finalizedReplayReport, &finalizedBridgeTrace, &error)) {
            std::cerr << "[visual-localization] finalized update replay failed: "
                      << error << std::endl;
            return false;
        }
        if (!WriteFinalizedBridgeTrace(
                finalizedBridgeTracePath, finalizedBridgeTrace, &error)) {
            std::cerr << "[visual-localization] finalized bridge trace failed: "
                      << error << std::endl;
            return false;
        }
        std::cout << "[visual-localization] finalized bridge trace written: "
                  << finalizedBridgeTracePath << std::endl;

        if (!options.finalized_similarity_ab_output.empty()) {
            finalizedSimilaritySessionSubmaps.reset(
                new ORB_SLAM3::SessionSubmapAccumulator(
                    sessionSubmapConfig));
            ORB_SLAM3::GlobalAnchorConfig similarityAnchorConfig =
                MakeGlobalAnchorConfig(options);
            similarityAnchorConfig.use_similarity_scale_fit = true;
            finalizedSimilarityReplayReport.local_mapping_idle =
                finalizedLocalMappingIdle;
            finalizedSimilarityReplayReport.
                local_mapping_remaining_keyframes =
                    finalizedLocalMappingRemainingKeyframes;
            finalizedSimilarityReplayReport.local_mapping_wait_ms =
                finalizedLocalMappingWaitMs;
            if (!ReplayFinalizedUpdate(
                    finalizedReplayInput, deferredUpdateFrames,
                    similarityAnchorConfig,
                    finalizedSimilaritySessionSubmaps.get(), nullptr,
                    &finalizedSimilarityReplayReport,
                    &finalizedSimilarityBridgeTrace, &error)) {
                std::cerr << "[visual-localization] finalized similarity "
                             "replay failed: " << error << std::endl;
                return false;
            }
            finalizedSimilaritySharedInputVerified =
                MatchingFinalizedReplayInputs(
                    finalizedReplayReport,
                    finalizedSimilarityReplayReport);
            if (!finalizedSimilaritySharedInputVerified) {
                std::cerr << "[visual-localization] finalized similarity A/B "
                             "input accounting diverged between replay arms"
                          << std::endl;
                return false;
            }
            if (!WriteFinalizedBridgeTrace(
                    finalizedSimilarityBridgeTracePath,
                    finalizedSimilarityBridgeTrace, &error)) {
                std::cerr << "[visual-localization] finalized similarity "
                             "bridge trace failed: " << error << std::endl;
                return false;
            }
            std::cout << "[visual-localization] finalized similarity bridge "
                         "trace written: "
                      << finalizedSimilarityBridgeTracePath << std::endl;
        }
    }

    ORB_SLAM3::VisualFeatureObservationVector updateObservations;
    ORB_SLAM3::VisualFeatureObservationVector closedGapUpdateObservations;
    ClosedGapUpdateReport closedGapUpdateReport;
    ClosedGapTrajectory closedGapTrajectory;
    ORB_SLAM3::SessionSubmapReport sessionSubmapReport;
    ORB_SLAM3::SessionSubmapAccumulator* outputSessionSubmaps =
        finalizedSessionSubmaps ? finalizedSessionSubmaps.get()
                                : &sessionSubmaps;
    if (!outputSessionSubmaps->Drain(
            &updateObservations, &sessionSubmapReport)) {
        std::cerr << "[visual-localization] session submap drain failed"
                  << std::endl;
        return false;
    }
    if (options.finalized_observation_update &&
        !postScanOnlyMapUpdateMode) {
        // The finalized replay is the only source for the primary update.
        // Keep the normal drain above for diagnostics and shadow arms, but do
        // not mix pre-BA and post-BA coordinates in one map generation.
        updateObservations = finalizedExplorationObservations;
        sessionSubmapReport = ORB_SLAM3::SessionSubmapReport();
        sessionSubmapReport.input_observations = updateObservations.size();
        sessionSubmapReport.stored_observations = updateObservations.size();
        sessionSubmapReport.committed_observations = updateObservations.size();
        if (updateObservations.empty() &&
            !(fixedScaleImuBootstrap &&
              fixedScaleImuReadyMapRevisions.empty())) {
            std::cerr << "[visual-localization] finalized observation update "
                         "has no usable observations; refusing an empty "
                         "map generation" << std::endl;
            return false;
        }
        if (!options.sparse_voxel_audit || !options.depth.empty()) {
            std::cerr << "[visual-localization] finalized observation update "
                         "requires the RGB-only sparse voxel audit" << std::endl;
            return false;
        }
    }
    if (retroactiveRegistrationAvailable && !retroactiveObservations.empty() &&
        options.depth.empty()) {
        // Stable online bridge observations are already represented by the
        // ordinary finalized path. The retroactive converter was asked for
        // unresolved frames only, so appending here adds recovered segments
        // without silently replacing the trusted observations.
        updateObservations.insert(updateObservations.end(),
                                  retroactiveObservations.begin(),
                                  retroactiveObservations.end());
        sessionSubmapReport.input_observations = updateObservations.size();
        sessionSubmapReport.stored_observations = updateObservations.size();
        std::cout << "[visual-localization] retroactive observations queued: "
                  << retroactiveObservations.size()
                  << " skipped_provisional_frames="
                  << retroactiveObservationReport.skipped_provisional_frames
                  << " skipped_ineligible_frames="
                  << retroactiveObservationReport.skipped_ineligible_frames
                  << std::endl;
    } else if (retroactiveRegistrationAvailable &&
               !retroactiveObservations.empty()) {
        std::cout << "[visual-localization] retroactive observations kept "
                     "diagnostic-only for non-RGB input" << std::endl;
    } else if (retroactiveRegistrationAvailable) {
        std::cout << "[visual-localization] retroactive observations kept "
                     "diagnostic-only: no eligible frames, "
                  << "skipped_ineligible_frames="
                  << retroactiveObservationReport.skipped_ineligible_frames
                  << " skipped_provisional_frames="
                  << retroactiveObservationReport.skipped_provisional_frames
                  << " skipped_stable_frames="
                  << retroactiveObservationReport.skipped_stable_frames
                  << " skipped_non_metric_frames="
                  << retroactiveObservationReport.skipped_non_metric_frames
                  << " unresolved_frames="
                  << retroactiveObservationReport.unresolved_frames
                  << std::endl;
    }
    if (finalizedBridgeReplayEnabled &&
        !options.finalized_observation_update) {
        if (!ResolveClosedGapUpdates(
                finalizedReplayInput, deferredUpdateFrames,
                &closedGapUpdateObservations, &closedGapUpdateReport,
                options.closed_gap_trajectory_output.empty()
                    ? nullptr : &closedGapTrajectory)) {
            std::cerr << "[visual-localization] closed-gap update resolution "
                         "failed" << std::endl;
            return false;
        }
        if (!WriteClosedGapTrajectory(
                options.closed_gap_trajectory_output, closedGapTrajectory,
                &error)) {
            std::cerr << "[visual-localization] " << error << std::endl;
            return false;
        }
        updateObservations.insert(
            updateObservations.end(), closedGapUpdateObservations.begin(),
            closedGapUpdateObservations.end());
        std::cout << "[visual-localization] closed-gap updates: accepted_gaps="
                  << closedGapUpdateReport.gaps_accepted
                  << " rejected_gaps="
                  << closedGapUpdateReport.gaps_rejected
                  << " frames=" << closedGapUpdateReport.frames_accepted
                  << " observations="
                  << closedGapUpdateReport.observations_resolved
                  << " scale_min=" << closedGapUpdateReport.minimum_scale
                  << " scale_max=" << closedGapUpdateReport.maximum_scale
                  << " rejected_observations="
                  << closedGapUpdateReport.observations_rejected
                  << std::endl;
    }
    ORB_SLAM3::VisualFeatureObservationVector alternateUpdateObservations;
    ORB_SLAM3::SessionSubmapReport alternateSessionSubmapReport;
    ORB_SLAM3::SessionSubmapAccumulator* outputAlternateSessionSubmaps =
        finalizedAlternateSessionSubmaps
            ? finalizedAlternateSessionSubmaps.get()
            : alternateSessionSubmaps.get();
    if (outputAlternateSessionSubmaps &&
        !outputAlternateSessionSubmaps->Drain(
            &alternateUpdateObservations,
            &alternateSessionSubmapReport)) {
        std::cerr << "[visual-localization] alternate session submap drain "
                     "failed" << std::endl;
        return false;
    }
    if (outputAlternateSessionSubmaps) {
        alternateUpdateObservations.insert(
            alternateUpdateObservations.end(),
            closedGapUpdateObservations.begin(),
            closedGapUpdateObservations.end());
    }
    ORB_SLAM3::VisualFeatureObservationVector
        finalizedSimilarityUpdateObservations;
    ORB_SLAM3::SessionSubmapReport finalizedSimilaritySessionSubmapReport;
    if (finalizedSimilaritySessionSubmaps &&
        !finalizedSimilaritySessionSubmaps->Drain(
            &finalizedSimilarityUpdateObservations,
            &finalizedSimilaritySessionSubmapReport)) {
        std::cerr << "[visual-localization] finalized similarity session "
                     "submap drain failed" << std::endl;
        return false;
    }
    if (finalizedSimilaritySessionSubmaps) {
        finalizedSimilarityUpdateObservations.insert(
            finalizedSimilarityUpdateObservations.end(),
            closedGapUpdateObservations.begin(),
            closedGapUpdateObservations.end());
    }

    const auto FilterFixedScaleSourceFrames =
        [&](ORB_SLAM3::VisualFeatureObservationVector* observations,
            const char* path) {
            if (!fixedScaleImuBootstrap || !observations) return;
            const std::size_t originalSize = observations->size();
            observations->erase(std::remove_if(observations->begin(),
                observations->end(),
                [&fixedScaleAuditedFrames](const ORB_SLAM3::VisualFeatureObservation& observation) {
                    return fixedScaleAuditedFrames.count(observation.frame_index) == 0;
                }), observations->end());
            std::cout << "[visual-localization] fixed-scale update source audit: path="
                      << path << " accepted=" << observations->size()
                      << " rejected=" << originalSize - observations->size()
                      << " eligible_frames=" << fixedScaleAuditedFrames.size()
                      << std::endl;
        };
    // Independent PnP triangulation is useful diagnostic geometry, but this
    // conservative mode also requires every persistent source observation
    // to retain the complete online frame eligibility.
    FilterFixedScaleSourceFrames(&anchoredTrackObservations, "anchored_track_input");
    if (anchoredTrackUpdate && !anchoredTrackObservations.empty()) {
        ORB_SLAM3::GroundTruthMapBuilderConfig config;
        config.minimum_observations = std::max(4, options.minimum_update_confirmations);
        config.minimum_parallax_deg = options.gt_map_minimum_parallax_deg;
        config.maximum_reprojection_rmse_px = options.gt_map_maximum_reprojection_rmse_px;
        config.maximum_reprojection_error_px = options.gt_map_maximum_reprojection_error_px;
        config.maximum_depth_m = options.gt_map_maximum_depth_m;
        config.maximum_camera_distance_m = options.gt_map_maximum_depth_m;
        ORB_SLAM3::GroundTruthPinholeCamera camera;
        camera.fx = runtime.camera.fx; camera.fy = runtime.camera.fy;
        camera.cx = runtime.camera.cx; camera.cy = runtime.camera.cy;
        ORB_SLAM3::GroundTruthMapBuilder reconstructor(config);
        ORB_SLAM3::VisualFeatureObservationVector reconstructed;
        ORB_SLAM3::FixedPoseFeatureRefinementReport reconstructionReport;
        if (!reconstructor.RefineFeatureObservations(camera, anchoredTrackObservations,
                &reconstructed, &reconstructionReport, &error)) {
            std::cerr << "[visual-localization] anchored track reconstruction failed: "
                      << error << std::endl;
            return false;
        }
        updateObservations.insert(updateObservations.end(), reconstructed.begin(), reconstructed.end());
        std::cout << "[visual-localization] anchored track reconstruction: tracks="
                  << reconstructionReport.input_tracks << " accepted="
                  << reconstructionReport.refined_tracks << " observations="
                  << reconstructed.size() << std::endl;
    }
    std::size_t postScanMapObservationsQueued = 0;
    if (postScanOnlyMapUpdateMode) {
        // Independent-coordinate queries must never fall back to online,
        // retroactive, or bridge-replay observations. Those paths require a
        // map_from_local gauge during tracking. The scan-end feature-map
        // registration above is the sole transform that may place this
        // round's observations in the persistent map frame.
        updateObservations.clear();
    }
    if ((postScanOnlyMapUpdateMode ||
         (queryUpdateEnabled && options.depth.empty())) &&
        !postScanMapObservations.empty()) {
        using ObservationIdentity = std::tuple<uint32_t, int, uint64_t>;
        std::set<ObservationIdentity> existingObservations;
        for (const ORB_SLAM3::VisualFeatureObservation& observation :
                 updateObservations) {
            if (observation.frame_index < 0 ||
                observation.track_id == ORB_SLAM3::kInvalidVisualTrackId) {
                continue;
            }
            existingObservations.insert(ObservationIdentity(
                observation.source_id, observation.frame_index,
                observation.track_id));
        }
        std::unordered_map<uint64_t, std::size_t> recordBySegmentId;
        for (std::size_t index = 0;
             index < postScanMapAlignmentRecords.size(); ++index) {
            recordBySegmentId[postScanMapAlignmentRecords[index].segment_id] = index;
        }
        for (ORB_SLAM3::VisualFeatureObservation& observation :
                 postScanMapObservations) {
            const ObservationIdentity identity(
                observation.source_id, observation.frame_index,
                observation.track_id);
            const bool inserted = existingObservations.insert(identity).second;
            const auto record = recordBySegmentId.find(observation.segment_id);
            if (!inserted) {
                if (record != recordBySegmentId.end()) {
                    ++postScanMapAlignmentRecords[record->second].
                        duplicate_observations;
                }
                continue;
            }
            updateObservations.push_back(std::move(observation));
            ++postScanMapObservationsQueued;
        }
        sessionSubmapReport.input_observations = updateObservations.size();
        sessionSubmapReport.stored_observations = updateObservations.size();
        std::cout << "[visual-localization] post-scan map observations: "
                  << "candidate=" << postScanMapObservations.size()
                  << " queued=" << postScanMapObservationsQueued
                  << " duplicate=" << postScanMapObservations.size() -
                         postScanMapObservationsQueued
                  << std::endl;
    }
    // This final check covers every primary/shadow input, including delayed
    // finalized, retroactive and closed-gap conversion. None can grant a
    // previously ineligible source frame persistent-update permission.
    if (!postScanOnlyMapUpdateMode) {
        FilterFixedScaleSourceFrames(&updateObservations, "primary_update");
    }
    FilterFixedScaleSourceFrames(&alternateUpdateObservations, "alternate_update");
    FilterFixedScaleSourceFrames(&finalizedSimilarityUpdateObservations,
                                "finalized_similarity_update");
    postScanMapObservationsQueued = 0;
    for (PostScanMapAlignmentRecord& record : postScanMapAlignmentRecords) {
        record.queued_observations = 0;
    }
    std::unordered_map<uint64_t, std::size_t> postScanRecordBySegmentId;
    for (std::size_t index = 0;
         index < postScanMapAlignmentRecords.size(); ++index) {
        postScanRecordBySegmentId[postScanMapAlignmentRecords[index].segment_id] = index;
    }
    for (const ORB_SLAM3::VisualFeatureObservation& observation :
             updateObservations) {
        if (observation.observation_origin != static_cast<uint8_t>(
                ORB_SLAM3::VisualObservationOrigin::
                    POST_SCAN_MAP_REGISTRATION)) {
            continue;
        }
        ++postScanMapObservationsQueued;
        const auto record = postScanRecordBySegmentId.find(observation.segment_id);
        if (record != postScanRecordBySegmentId.end()) {
            ++postScanMapAlignmentRecords[record->second].queued_observations;
        }
    }
    if (queryUpdateEnabled &&
        !WritePostScanMapAlignmentDiagnostics(
            postScanAlignmentPath, postScanMapAlignmentRecords, &error)) {
        std::cerr << "[visual-localization] " << error << std::endl;
        return false;
    }
    ORB_SLAM3::VisualFeatureObservationVector auditedObservations =
        updateObservations;
    ORB_SLAM3::SparseRgbVoxelAuditReport sparseVoxelAuditReport;
    bool sparseVoxelAuditPassed = false;
    ORB_SLAM3::VisualFeatureObservationVector alternateAuditedObservations;
    ORB_SLAM3::SparseRgbVoxelAuditReport alternateSparseVoxelAuditReport;
    bool alternateSparseVoxelAuditPassed = false;
    ORB_SLAM3::VisualFeatureObservationVector jointGateAuditedObservations;
    ORB_SLAM3::SparseRgbVoxelAuditReport jointGateAuditReport;
    bool jointGateAuditPassed = false;
    ORB_SLAM3::VisualFeatureObservationVector
        finalizedSimilarityAuditedObservations;
    ORB_SLAM3::SparseRgbVoxelAuditReport
        finalizedSimilaritySparseVoxelAuditReport;
    bool finalizedSimilaritySparseVoxelAuditPassed = false;
    const bool pureRgbUpdate = options.depth.empty();
    const bool retroactiveAuditRequired =
        retroactiveRegistrationAvailable && !retroactiveObservations.empty();
    const bool postScanAlignmentAuditRequired =
        postScanOnlyMapUpdateMode;
    const bool sparseVoxelAuditEnabled =
        pureRgbUpdate && (options.sparse_voxel_audit || retroactiveAuditRequired ||
                          postScanAlignmentAuditRequired);
    if (options.finalized_observation_update &&
        !postScanOnlyMapUpdateMode &&
        finalizedObservationCapture && !auditedObservations.empty() &&
        !sparseVoxelAuditEnabled) {
        std::cerr << "[visual-localization] finalized observation update "
                     "requires sparse RGB auditing" << std::endl;
        return false;
    }
    if (queryUpdateEnabled && sparseVoxelAuditEnabled) {
        auto sparseConfig = MakeSparseRgbVoxelConfig(options);
        if (relaxedUpdateProfile && postScanOnlyMapUpdateMode)
            sparseConfig.ApplyRelaxedUpdateProfile();
        std::cout << "[visual-localization] sparse RGB update limits: track_frames="
                  << sparseConfig.minimum_track_observation_frames
                  << " descriptor_distance=" << sparseConfig.maximum_track_descriptor_distance
                  << " position_uncertainty_m=" << sparseConfig.maximum_position_uncertainty_m
                  << std::endl;
        ORB_SLAM3::SparseRgbVoxelEvidenceAccumulator sparseVoxelAccumulator(
            sparseConfig);
        if (!sparseVoxelAccumulator.Audit(
                updateObservations, primaryUpdateMap->Features(),
                &auditedObservations, &sparseVoxelAuditReport, &error)) {
            std::cerr << "[visual-localization] sparse RGB voxel audit failed: "
                      << error << std::endl;
            return false;
        }
        sparseVoxelAuditPassed =
            sparseVoxelAuditReport.reference_overlap_passed;
        if (!options.sparse_voxel_segment_ab_output.empty()) {
            ORB_SLAM3::SparseRgbVoxelEvidenceAccumulator
                jointGateAccumulator(MakeSparseRgbSegmentGateConfig(options));
            if (!jointGateAccumulator.Audit(
                    updateObservations, primaryUpdateMap->Features(),
                    &jointGateAuditedObservations, &jointGateAuditReport,
                    &error)) {
                std::cerr << "[visual-localization] joint segment-gate sparse "
                             "RGB voxel audit failed: " << error << std::endl;
                return false;
            }
            jointGateAuditPassed =
                jointGateAuditReport.reference_overlap_passed &&
                jointGateAuditReport.segment_gate_passed;
        }
        if (alternateSessionSubmaps) {
            ORB_SLAM3::SparseRgbVoxelEvidenceAccumulator
                alternateSparseVoxelAccumulator(
                    MakeSparseRgbVoxelConfig(options));
            if (!alternateSparseVoxelAccumulator.Audit(
                    alternateUpdateObservations, primaryUpdateMap->Features(),
                    &alternateAuditedObservations,
                    &alternateSparseVoxelAuditReport, &error)) {
                std::cerr << "[visual-localization] alternate sparse RGB "
                             "voxel audit failed: " << error << std::endl;
                return false;
            }
            alternateSparseVoxelAuditPassed =
                alternateSparseVoxelAuditReport.reference_overlap_passed;
        }
        if (finalizedSimilaritySessionSubmaps) {
            ORB_SLAM3::SparseRgbVoxelEvidenceAccumulator
                similaritySparseVoxelAccumulator(
                    MakeSparseRgbVoxelConfig(options));
            if (!similaritySparseVoxelAccumulator.Audit(
                    finalizedSimilarityUpdateObservations,
                    primaryUpdateMap->Features(),
                    &finalizedSimilarityAuditedObservations,
                    &finalizedSimilaritySparseVoxelAuditReport, &error)) {
                std::cerr << "[visual-localization] finalized similarity "
                             "sparse RGB voxel audit failed: "
                          << error << std::endl;
                return false;
            }
            finalizedSimilaritySparseVoxelAuditPassed =
                finalizedSimilaritySparseVoxelAuditReport.
                    reference_overlap_passed;
        }
    } else if (!sparseVoxelAuditEnabled) {
        // Explicit baseline mode: retain delayed-submap observations without
        // the positive-only voxel audit, so experiments can quantify its
        // effect independently.
        sparseVoxelAuditPassed = !auditedObservations.empty();
        sparseVoxelAuditReport.input_observations =
            auditedObservations.size();
        sparseVoxelAuditReport.accepted_observations =
            auditedObservations.size();
        if (alternateSessionSubmaps) {
            alternateAuditedObservations = alternateUpdateObservations;
            alternateSparseVoxelAuditPassed =
                !alternateAuditedObservations.empty();
            alternateSparseVoxelAuditReport.input_observations =
                alternateAuditedObservations.size();
            alternateSparseVoxelAuditReport.accepted_observations =
                alternateAuditedObservations.size();
        }
        if (finalizedSimilaritySessionSubmaps) {
            finalizedSimilarityAuditedObservations =
                finalizedSimilarityUpdateObservations;
            finalizedSimilaritySparseVoxelAuditPassed =
                !finalizedSimilarityAuditedObservations.empty();
            finalizedSimilaritySparseVoxelAuditReport.input_observations =
                finalizedSimilarityAuditedObservations.size();
            finalizedSimilaritySparseVoxelAuditReport.accepted_observations =
                finalizedSimilarityAuditedObservations.size();
        }
    }

    ORB_SLAM3::FixedPoseFeatureRefinementReport refinementReport;
    if (queryUpdateEnabled && pureRgbUpdate && runtime.pinhole_camera &&
        !auditedObservations.empty()) {
        ORB_SLAM3::GroundTruthMapBuilderConfig refinementConfig;
        refinementConfig.minimum_observations = static_cast<std::size_t>(
            relaxedUpdateProfile
                ? 2
                : std::max(2, options.gt_map_minimum_observations));
        refinementConfig.minimum_parallax_deg = relaxedUpdateProfile
            ? 0.1f : options.gt_map_minimum_parallax_deg;
        refinementConfig.minimum_depth_m = options.gt_map_minimum_depth_m;
        refinementConfig.maximum_depth_m = options.gt_map_maximum_depth_m;
        refinementConfig.maximum_camera_distance_m =
            options.gt_map_maximum_depth_m;
        refinementConfig.maximum_reprojection_rmse_px = relaxedUpdateProfile
            ? 8.0f : options.gt_map_maximum_reprojection_rmse_px;
        refinementConfig.maximum_reprojection_error_px = relaxedUpdateProfile
            ? 12.0f : options.gt_map_maximum_reprojection_error_px;
        ORB_SLAM3::GroundTruthPinholeCamera refinementCamera;
        refinementCamera.fx = runtime.camera.fx;
        refinementCamera.fy = runtime.camera.fy;
        refinementCamera.cx = runtime.camera.cx;
        refinementCamera.cy = runtime.camera.cy;
        ORB_SLAM3::GroundTruthMapBuilder refiner(refinementConfig);
        ORB_SLAM3::VisualFeatureObservationVector refined;
        if (!refiner.RefineFeatureObservations(
                refinementCamera, auditedObservations, &refined,
                &refinementReport, &error)) {
            std::cerr << "[visual-localization] fixed-pose feature refinement "
                         "failed: " << error << std::endl;
            return false;
        }
        auditedObservations = std::move(refined);
        std::cout << "[visual-localization] fixed-pose feature refinement: "
                  << "tracks=" << refinementReport.input_tracks
                  << " refined=" << refinementReport.refined_tracks
                  << " rejected=" << refinementReport.rejected_tracks
                  << " observations="
                  << refinementReport.output_observations << "/"
                  << refinementReport.input_observations << std::endl;
        if (postScanOnlyMapUpdateMode && !postScanTrustedViews.empty()) {
            std::size_t independentlyRefinedTracks = 0;
            if (!ORB_SLAM3::PostScanTrustedValidation::RefineObservations(auditedObservations,
                    postScanTrustedViews,runtime.camera,&refined,&independentlyRefinedTracks,&error)) return false;
            auditedObservations = std::move(refined);
            std::cout << "[visual-localization] independently anchored new-track refinement: tracks="
                      << independentlyRefinedTracks << " prior_geometry_changed=0" << std::endl;
        }
    }

    if (!options.session_track_diagnostics_prefix.empty()) {
        const std::string& prefix =
            options.session_track_diagnostics_prefix;
        if (!WriteTrackDiagnostics(
                prefix + "_primary_tracks.csv", updateObservations,
                &error) ||
            !WriteTrackDiagnostics(
                prefix + "_primary_audited_tracks.csv",
                auditedObservations, &error)) {
            std::cerr << "[visual-localization] track diagnostics failed: "
                      << error << std::endl;
            return false;
        }
        if (alternateSessionSubmaps &&
            (!WriteTrackDiagnostics(
                 prefix + "_shadow_tracks.csv",
                 alternateUpdateObservations, &error) ||
             !WriteTrackDiagnostics(
                 prefix + "_shadow_audited_tracks.csv",
                 alternateAuditedObservations, &error))) {
            std::cerr << "[visual-localization] shadow track diagnostics "
                         "failed: " << error << std::endl;
            return false;
        }
        if (finalizedSimilaritySessionSubmaps &&
            (!WriteTrackDiagnostics(
                 prefix + "_similarity_tracks.csv",
                 finalizedSimilarityUpdateObservations, &error) ||
             !WriteTrackDiagnostics(
                 prefix + "_similarity_audited_tracks.csv",
                 finalizedSimilarityAuditedObservations, &error))) {
            std::cerr << "[visual-localization] finalized similarity track "
                         "diagnostics failed: " << error << std::endl;
            return false;
        }
        if (!options.sparse_voxel_segment_ab_output.empty() &&
            (!WriteTrackDiagnostics(
                 prefix + "_shadow_tracks.csv", updateObservations,
                 &error) ||
             !WriteTrackDiagnostics(
                 prefix + "_shadow_audited_tracks.csv",
                 jointGateAuditedObservations, &error) ||
             !WriteSegmentAuditDiagnostics(
                 prefix + "_shadow_segment_audit.csv",
                 jointGateAuditReport, &error))) {
            std::cerr << "[visual-localization] joint-gate shadow track "
                         "diagnostics failed: " << error << std::endl;
            return false;
        }
        std::cout << "[visual-localization] track diagnostics written: "
                  << prefix << "_primary[_audited]_tracks.csv";
        if (alternateSessionSubmaps ||
            !options.sparse_voxel_segment_ab_output.empty()) {
            std::cout << " and " << prefix
                      << "_shadow[_audited]_tracks.csv plus segment audit";
        }
        if (finalizedSimilaritySessionSubmaps) {
            std::cout << " and " << prefix
                      << "_similarity[_audited]_tracks.csv";
        }
        std::cout << std::endl;
    }

    const double queryElapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - queryStartTime).count();
    ORB_SLAM3::VisualFeatureMapUpdateReport updateReport;
    ORB_SLAM3::VisualFeatureMapUpdateReport alternateUpdateReport;
    ORB_SLAM3::VisualFeatureMapUpdateReport jointGateUpdateReport;
    ORB_SLAM3::VisualFeatureMapUpdateReport lifecycleViewpointAbUpdateReport;
    ORB_SLAM3::VisualFeatureMapUpdateReport
        finalizedSimilarityUpdateReport;
    ObservationOriginUpdateStats closedGapOriginStats;
    ORB_SLAM3::VisualFeatureObservationAssociationVector updateAssociations;
    ORB_SLAM3::VisualFeatureObservationAssociationVector
        alternateUpdateAssociations;
    ORB_SLAM3::VisualFeatureObservationAssociationVector
        jointGateUpdateAssociations;
    ORB_SLAM3::VisualFeatureObservationAssociationVector
        lifecycleViewpointAbUpdateAssociations;
    ORB_SLAM3::VisualFeatureObservationAssociationVector
        finalizedSimilarityUpdateAssociations;
    bool updateCommitted = false;
    bool alternateUpdateCommitted = false;
    bool jointGateUpdateCommitted = false;
    bool lifecycleViewpointAbUpdateCommitted = false;
    bool finalizedSimilarityUpdateCommitted = false;
    double updateLatencyMs = 0.0;
    double alternateUpdateLatencyMs = 0.0;
    double jointGateUpdateLatencyMs = 0.0;
    double lifecycleViewpointAbUpdateLatencyMs = 0.0;
    double finalizedSimilarityUpdateLatencyMs = 0.0;
    ORB_SLAM3::VisualFeatureMapUpdateConfig updateConfig{
        options.max_features,
        options.minimum_update_confirmations,
        options.minimum_update_frame_gap,
        options.maximum_update_spread_m,
        options.maximum_update_descriptor_distance,
        0.15f,
        options.maximum_pending_update_clusters,
        2,
        options.sparse_voxel_max_uncertainty_m,
        true};
    if (relaxedUpdateProfile) updateConfig.ApplyRelaxedUpdateProfile();
    updateConfig.preserve_existing_records = postScanOnlyMapUpdateMode;
    if (postScanOnlyMapUpdateMode) updateConfig.refine_existing_geometry = false;

    // The query and historical relocation passes used one immutable lifecycle
    // state for the whole scan. Apply the staged evidence only after all
    // tracking and registration decisions are complete, immediately before
    // constructing the output-map variants and fusing new observations.
    if (queryUpdateEnabled && postScanOnlyMapUpdateMode &&
        finalizedMappingBackendsIdle && primaryUpdateIndex) {
        if (!ORB_SLAM3::PostScanAppearanceUpdate::Audit(*primaryUpdateMap,
                trustedReferenceBoundary, postScanAppearanceFrames, runtime.camera,
                ORB_SLAM3::PostScanAppearanceUpdate::Config(),
                &postScanAppearanceAudit, &error)) {
            std::cerr << "[visual-localization] prior appearance audit failed: " << error << std::endl;
            return false;
        }
        appearanceAuditPassed = !postScanAppearanceAudit.observations.empty();
        if (!WritePostScanAppearanceAudit(appearanceAuditPath,
                postScanAppearanceAudit, runtime.camera, &error)) return false;
        std::cout << "[visual-localization] scan-end prior appearance audit: frames="
                  << postScanAppearanceAudit.report.frames_supported
                  << " leaveout_verified=" << postScanAppearanceAudit.report.leave_one_out_verified
                  << " supported_features=" << postScanAppearanceAudit.report.features_supported
                  << " observations=" << postScanAppearanceAudit.observations.size()
                  << " geometry_updates=0 appended_features=0" << std::endl;
        if (independentCoordinateMode && options.lifecycle_updates) {
            ORB_SLAM3::PostScanReferenceChangeAudit::Config referenceConfig;
            referenceConfig.allow_descriptor_absence_misses = true;
            referenceConfig.validate_unverified_candidates = true;
            referenceConfig.maximum_viewpoint_angle_deg =
                std::min(60.0f, options.lifecycle_max_viewpoint_angle_deg);
            if (!ORB_SLAM3::PostScanReferenceChangeAudit::SaveFramesAtomic(
                    referenceFramesPath, postScanReferenceFrames, &error) ||
                !ORB_SLAM3::PostScanReferenceChangeAudit::Audit(
                    *primaryUpdateMap, trustedReferenceBoundary,
                    postScanReferenceFrames, runtime.camera, referenceConfig,
                    &postScanReferenceAudit, &error, primaryUpdateIndex,
                    &postScanAppearanceAudit) ||
                !ORB_SLAM3::PostScanReferenceChangeAudit::SaveReportAtomic(
                    referenceAuditPath, postScanReferenceAudit, &error)) {
                std::cerr << "[visual-localization] prior reference change audit failed: "
                          << error << std::endl;
                return false;
            }
            std::cout << "[visual-localization] scan-end reference change audit: matched="
                      << postScanReferenceAudit.report.matched_evidence
                      << " weak_misses=" << postScanReferenceAudit.report.weak_miss_evidence
                      << " candidate_matches=" << postScanReferenceAudit.report.candidate_matched_evidence
                      << " geometry_updates=0" << std::endl;
        }
    }
    const bool runFixedScaleUpdateReady = postScanOnlyMapUpdateMode ||
        !fixedScaleImuBootstrap || !fixedScaleImuReadyMapRevisions.empty();
    const bool mapReliabilityAuditRequired = sparseVoxelAuditEnabled ||
        postScanOnlyMapUpdateMode ||
        !options.finalized_similarity_ab_output.empty();
    const bool postScanSourceReady = !postScanOnlyMapUpdateMode ||
        (finalizedMappingBackendsIdle &&
         postScanMapObservationsQueued > 0);
    const bool primaryUpdateAllowed = runFixedScaleUpdateReady &&
        postScanSourceReady && !auditedObservations.empty() &&
        (!mapReliabilityAuditRequired || sparseVoxelAuditPassed);
    if (queryUpdateEnabled && postScanOnlyMapUpdateMode && independentCoordinateMode &&
        finalizedMappingBackendsIdle && primaryUpdateIndex &&
        !postScanReferenceAudit.evidence.empty()) {
        auto referenceLifecycleConfig = lifecycleConfig;
        referenceLifecycleConfig.allow_verified_revalidation = true;
        referenceLifecycleConfig.allow_unverified_candidate_validation = true;
        referenceLifecycleConfig.minimum_trusted_validation_count = 3;
        if (!beliefAdapter->UpdateReferenceEvidence(primaryUpdateMap,
                trustedReferenceBoundary, postScanReferenceAudit.evidence,
                referenceLifecycleConfig, &postScanReferenceMerge, &error)) return false;
        referenceMaintenanceCommitted = postScanReferenceMerge.valid_observations > 0;
        std::cout << "[visual-localization] inherited candidate validation: considered="
                  << postScanReferenceAudit.report.candidate_features_considered
                  << " matched_evidence=" << postScanReferenceAudit.report.candidate_matched_evidence
                  << " newly_verified=" << postScanReferenceMerge.reference_lifecycle.newly_verified
                  << " phase=maintenance" << std::endl;
        AccumulateLifecycleReport(postScanReferenceMerge.reference_lifecycle, &lifecycleTotals);
    }
    std::size_t committedLifecycleEvidenceCount = 0;
    std::size_t committedLifecycleMapTargets = 0;
    for (const PendingLifecycleTarget& pending : pendingLifecycleTargets) {
        if (!pending.target) {
            std::cerr << "[visual-localization] deferred lifecycle target is "
                         "null after scan" << std::endl;
            return false;
        }
        const bool outputTarget = queryUpdateEnabled && primaryUpdateAllowed &&
            !postScanOnlyMapUpdateMode &&
            (pending.target == primaryUpdateMap ||
             (lifecycleViewpointAbMap &&
              pending.target == lifecycleViewpointAbMap.get()));
        if (!outputTarget) continue;
        const auto preview = lifecyclePreviewMaps.find(pending.target);
        if (preview == lifecyclePreviewMaps.end() || !preview->second) {
            std::cerr << "[visual-localization] deferred lifecycle preview "
                         "is missing after scan" << std::endl;
            return false;
        }
        *pending.target = std::move(*preview->second);
        ++committedLifecycleMapTargets;
        committedLifecycleEvidenceCount += pending.evidence_count;
    }
    std::cout << "[visual-localization] deferred lifecycle commit: "
              << "map_targets=" << committedLifecycleMapTargets
              << " evidence=" << committedLifecycleEvidenceCount
              << " staged_targets=" << pendingLifecycleTargets.size()
              << " staged_evidence=" << deferredLifecycleEvidenceCount
              << " update_allowed=" << (primaryUpdateAllowed ? 1 : 0)
              << " phase=scan_end" << std::endl;

    // Clone before applying either observation set. Both A/B maps therefore
    // begin with identical lifecycle state and reference landmarks.
    std::unique_ptr<ORB_SLAM3::VisualFeatureMap> alternateFeatureMap;
    if (!options.session_local_anchor_ab_output.empty()) {
        alternateFeatureMap.reset(
            new ORB_SLAM3::VisualFeatureMap(featureMap));
    }
    std::unique_ptr<ORB_SLAM3::VisualFeatureMap> jointGateFeatureMap;
    if (!options.sparse_voxel_segment_ab_output.empty()) {
        jointGateFeatureMap.reset(
            new ORB_SLAM3::VisualFeatureMap(featureMap));
    }
    std::unique_ptr<ORB_SLAM3::VisualFeatureMap>
        finalizedSimilarityFeatureMap;
    if (!options.finalized_similarity_ab_output.empty()) {
        finalizedSimilarityFeatureMap.reset(
            new ORB_SLAM3::VisualFeatureMap(featureMap));
    }
    // Appearance evidence addresses the immutable pre-update XYZ. Merge it
    // before geometry, then publish both observation sets in one bundle.
    if (queryUpdateEnabled && postScanOnlyMapUpdateMode &&
        finalizedMappingBackendsIdle && appearanceAuditPassed) {
        if (!beliefAdapter->UpdateAppearances(primaryUpdateMap,
                postScanAppearanceAudit.observations, postScanAppearanceAudit.associations,
                ORB_SLAM3::VisualFeatureAppearanceUpdateConfig(),
                &appearanceAssociations, &postScanAppearanceMerge, &error,
                !primaryUpdateAllowed)) {
            std::cerr << "[visual-localization] prior appearance merge failed: " << error << std::endl;
            return false;
        }
        appearanceOnlyCommitted = postScanAppearanceMerge.appearance_update.features_refreshed > 0;
        std::cout << "[visual-localization] joint appearance maintenance: features="
                  << postScanAppearanceMerge.appearance_update.features_refreshed
                  << " descriptor_rows_added=" << postScanAppearanceMerge.appearance_update.descriptor_rows_added
                  << " alongside_geometry=" << (primaryUpdateAllowed ? 1 : 0) << std::endl;
    }
    // Preserve the independently replayable maintenance stage, then append
    // geometry without modifying any of its inherited feature records.
    if (queryUpdateEnabled && primaryUpdateAllowed && referenceMaintenanceCommitted) {
        if (!SaveUpdatedMap(*primaryUpdateMap, maintenanceStageOutput, "maintenance-stage",
                "maintenance_stage", primaryUpdateIndex, primaryBaseFeatureCount,
                primaryUpdateCamera, postScanAppearanceAudit.observations,
                appearanceAssociations, nullptr)) return false;
    }
    if (queryUpdateEnabled && primaryUpdateAllowed) {
        const auto updateStartTime = std::chrono::steady_clock::now();
        if (!beliefAdapter->Update(primaryUpdateMap, auditedObservations,
                updateConfig, &updateAssociations, &beliefUpdateReport, &error, beliefViews)) {
            std::cerr << "[visual-localization] feature-map update failed: "
                      << error << std::endl;
            return false;
        }
        updateReport = beliefUpdateReport.feature_update;
        if (postScanOnlyMapUpdateMode && primaryUpdateIndex &&
            !postScanTrustedViews.empty()) {
            ORB_SLAM3::VisualFeatureLifecycleEvidenceVector validationEvidence;
            ORB_SLAM3::PostScanTrustedValidation::Report validationReport;
            ORB_SLAM3::PostScanTrustedValidation::Config validationConfig;
            if (relaxedUpdateProfile) {
                validationConfig.minimum_independent_views = 2;
                validationConfig.maximum_reprojection_error_px = 5.0f;
                validationConfig.maximum_association_position_error_m = 0.20f;
                validationConfig.maximum_descriptor_distance = 80;
            }
            validationConfig.revalidate_verified_features = true;
            if (!ORB_SLAM3::PostScanTrustedValidation::Validate(
                    *primaryUpdateMap, primaryBaseFeatureCount,
                    auditedObservations, updateAssociations, postScanTrustedViews,
                    runtime.camera, validationConfig,
                    &validationEvidence, &validationReport, &error)) {
                std::cerr << "[visual-localization] appended feature validation failed: "
                          << error << std::endl;
                return false;
            }
            ORB_SLAM3::VisualFeatureLifecycleReport validationLifecycle;
            auto validationLifecycleConfig = lifecycleConfig;
            validationLifecycleConfig.allow_verified_revalidation = true;
            if (!primaryUpdateMap->ApplyLifecycleEvidence(validationEvidence,
                    validationLifecycleConfig, &validationLifecycle, &error)) return false;
            AccumulateLifecycleReport(validationLifecycle, &lifecycleTotals);
            std::cout << "[visual-localization] scan-end trusted feature validation: views="
                      << validationReport.trusted_views
                      << " supported_features=" << validationReport.appended_features_supported
                      << " evidence=" << validationReport.output_evidence
                      << " newly_verified=" << validationLifecycle.newly_verified
                      << " reference_boundary=" << trustedReferenceBoundary << std::endl;
        }
        std::cout << "[visual-localization] legacy belief update: "
                  << "observations=" << beliefUpdateReport.input_observations
                  << " hit_voxels=" << beliefUpdateReport.hit_voxels
                  << " promoted=" << beliefUpdateReport.promoted_voxels
                  << " demoted=" << beliefUpdateReport.demoted_voxels
                  << " pending=" << beliefUpdateReport.pending_voxels
                  << " trusted_views=" << beliefViews.size()
                  << " retroactive_views="
                  << retroactiveBeliefViewsAdded
                  << " projected_confirmed=" << beliefUpdateReport.merge.projected_confirmed
                  << " projected_missed=" << beliefUpdateReport.merge.projected_missed
                  << " obsolete_features=" << beliefUpdateReport.obsolete_features
                  << " appended_features=" << beliefUpdateReport.appended_features
                  << std::endl;
        closedGapOriginStats = CountObservationOriginUpdate(
            auditedObservations, updateAssociations,
            primaryBaseFeatureCount,
            ORB_SLAM3::VisualObservationOrigin::CLOSED_SLAM_GAP);
        std::cout << "[visual-localization] closed-gap map contribution: "
                  << "observations=" << closedGapOriginStats.observations
                  << " associated="
                  << closedGapOriginStats.associated_observations
                  << " appended_observations="
                  << closedGapOriginStats.appended_observations
                  << " appended_features="
                  << closedGapOriginStats.appended_features
                  << " exclusive_features="
                  << closedGapOriginStats.exclusively_appended_features
                  << std::endl;
        const ObservationOriginUpdateStats postScanOriginStats =
            CountObservationOriginUpdate(
                auditedObservations, updateAssociations,
                primaryBaseFeatureCount,
                ORB_SLAM3::VisualObservationOrigin::
                    POST_SCAN_MAP_REGISTRATION);
        std::cout << "[visual-localization] post-scan aligned map contribution: "
                  << "observations=" << postScanOriginStats.observations
                  << " associated="
                  << postScanOriginStats.associated_observations
                  << " appended_observations="
                  << postScanOriginStats.appended_observations
                  << " appended_features="
                  << postScanOriginStats.appended_features
                  << " exclusive_features="
                  << postScanOriginStats.exclusively_appended_features
                  << std::endl;
        auto committedObservations = auditedObservations;
        auto committedAssociations = updateAssociations;
        for (std::size_t i = 0; i < appearanceAssociations.size(); ++i) {
            if (appearanceAssociations[i] == ORB_SLAM3::kInvalidVisualFeatureIndex) continue;
            auto observation = postScanAppearanceAudit.observations[i];
            observation.position = primaryUpdateMap->Features()[appearanceAssociations[i]].position;
            committedObservations.push_back(std::move(observation));
            committedAssociations.push_back(appearanceAssociations[i]);
        }
        if (!SaveUpdatedMap(*primaryUpdateMap, primaryUpdateOutput, "primary",
                            referenceFirstUpdateEnabled
                                ? "reference_first_fallback" : "primary",
                            primaryUpdateIndex, primaryBaseFeatureCount,
                            primaryUpdateCamera,
                            committedObservations, committedAssociations,
                            sparseVoxelAuditEnabled
                                ? &sparseVoxelAuditReport : nullptr)) {
            return false;
        }
        updateCommitted = true;
        updateLatencyMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - updateStartTime).count();
    } else if (queryUpdateEnabled && postScanOnlyMapUpdateMode &&
               finalizedMappingBackendsIdle &&
               (appearanceAuditPassed || referenceMaintenanceCommitted)) {
        const auto updateStartTime = std::chrono::steady_clock::now();
        const auto& appearanceUpdate = postScanAppearanceMerge.appearance_update;
        appearanceOnlyCommitted = appearanceUpdate.features_refreshed > 0;
        if (appearanceOnlyCommitted || referenceMaintenanceCommitted) {
            if (!SaveUpdatedMap(*primaryUpdateMap, primaryUpdateOutput, "primary",
                    referenceMaintenanceCommitted ? "reference_maintenance" : "appearance_only",
                    primaryUpdateIndex, primaryBaseFeatureCount,
                    primaryUpdateCamera, postScanAppearanceAudit.observations,
                    appearanceAssociations, nullptr)) return false;
            updateCommitted = true;
        }
        updateLatencyMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - updateStartTime).count();
        std::cout << "[visual-localization] scan-end reference maintenance: features="
                  << appearanceUpdate.features_refreshed
                  << " lifecycle_evidence=" << postScanReferenceMerge.valid_observations
                  << " descriptor_rows_added=" << appearanceUpdate.descriptor_rows_added
                  << " descriptor_rows_replaced=" << appearanceUpdate.descriptor_rows_replaced
                  << " validated_observations=" << appearanceUpdate.accepted_observations
                  << " hit_voxels=" << postScanAppearanceMerge.hit_voxels
                  << " geometry_changes=0 appended_features=0 committed="
                  << (updateCommitted ? 1 : 0) << std::endl;
    } else if (queryUpdateEnabled && postScanOnlyMapUpdateMode &&
               !finalizedMappingBackendsIdle) {
        std::cout << "[visual-localization] persistent update skipped: "
                     "LocalMapping did not drain before the scan-end audit"
                  << std::endl;
    } else if (queryUpdateEnabled && postScanOnlyMapUpdateMode &&
               postScanMapObservationsQueued == 0) {
        std::cout << "[visual-localization] persistent update skipped: "
                     "no reliable scan-end map registration produced usable "
                     "observations"
                  << std::endl;
    } else if (queryUpdateEnabled && !runFixedScaleUpdateReady) {
        std::cout << "[visual-localization] persistent update skipped: "
                     "no audited fixed-scale IMU solution" << std::endl;
    } else if (queryUpdateEnabled && !primaryUpdateAllowed &&
               mapReliabilityAuditRequired) {
        std::cout << "[visual-localization] persistent update skipped: "
                     "required sparse RGB voxel reliability audit did not pass"
                  << std::endl;
    }
    if (runFixedScaleUpdateReady && primaryUpdateAllowed &&
        lifecycleViewpointAbMap) {
        const auto updateStartTime = std::chrono::steady_clock::now();
        if (!lifecycleViewpointAbMap->AppendConfirmedObservations(
                auditedObservations, updateConfig,
                &lifecycleViewpointAbUpdateReport, &error,
                &lifecycleViewpointAbUpdateAssociations)) {
            std::cerr << "[visual-localization] lifecycle viewpoint shadow "
                         "feature-map update failed: " << error << std::endl;
            return false;
        }
        if (!SaveUpdatedMap(*lifecycleViewpointAbMap,
                            options.lifecycle_viewpoint_ab_output,
                            "lifecycle viewpoint shadow",
                            "viewpoint_lifecycle", keyframeIndexLoaded
                                ? &keyframeIndex : nullptr,
                            referenceFeatureCount, mapCamera,
                            auditedObservations,
                            lifecycleViewpointAbUpdateAssociations,
                            sparseVoxelAuditEnabled
                                ? &sparseVoxelAuditReport : nullptr)) {
            return false;
        }
        lifecycleViewpointAbUpdateCommitted = true;
        lifecycleViewpointAbUpdateLatencyMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - updateStartTime).count();
    }
    if (runFixedScaleUpdateReady && alternateFeatureMap) {
        const auto updateStartTime = std::chrono::steady_clock::now();
        if (!alternateFeatureMap->AppendConfirmedObservations(
                alternateAuditedObservations, updateConfig,
                &alternateUpdateReport, &error,
                &alternateUpdateAssociations)) {
            std::cerr << "[visual-localization] shadow feature-map update "
                         "failed: " << error << std::endl;
            return false;
        }
        if (!SaveUpdatedMap(*alternateFeatureMap,
                            options.session_local_anchor_ab_output,
                            "shadow", "shadow",
                            keyframeIndexLoaded ? &keyframeIndex : nullptr,
                            referenceFeatureCount, mapCamera,
                            alternateAuditedObservations,
                            alternateUpdateAssociations,
                            sparseVoxelAuditEnabled
                                ? &alternateSparseVoxelAuditReport : nullptr)) {
            return false;
        }
        alternateUpdateCommitted = true;
        alternateUpdateLatencyMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - updateStartTime).count();
    }
    if (runFixedScaleUpdateReady && jointGateFeatureMap) {
        const auto updateStartTime = std::chrono::steady_clock::now();
        if (!jointGateFeatureMap->AppendConfirmedObservations(
                jointGateAuditedObservations, updateConfig,
                &jointGateUpdateReport, &error,
                &jointGateUpdateAssociations)) {
            std::cerr << "[visual-localization] joint-gate shadow feature-map "
                         "update failed: " << error << std::endl;
            return false;
        }
        if (!SaveUpdatedMap(*jointGateFeatureMap,
                            options.sparse_voxel_segment_ab_output,
                            "joint-gate shadow", "joint_gate_shadow",
                            keyframeIndexLoaded ? &keyframeIndex : nullptr,
                            referenceFeatureCount, mapCamera,
                            jointGateAuditedObservations,
                            jointGateUpdateAssociations,
                            sparseVoxelAuditEnabled
                                ? &jointGateAuditReport : nullptr)) {
            return false;
        }
        jointGateUpdateCommitted = true;
        jointGateUpdateLatencyMs =
            std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - updateStartTime).count();
    }
    if (runFixedScaleUpdateReady && finalizedSimilarityFeatureMap &&
        finalizedSimilaritySparseVoxelAuditPassed) {
        const auto updateStartTime = std::chrono::steady_clock::now();
        if (!finalizedSimilarityFeatureMap->AppendConfirmedObservations(
                finalizedSimilarityAuditedObservations, updateConfig,
                &finalizedSimilarityUpdateReport, &error,
                &finalizedSimilarityUpdateAssociations)) {
            std::cerr << "[visual-localization] finalized similarity "
                         "feature-map update failed: " << error << std::endl;
            return false;
        }
        if (!SaveUpdatedMap(
                *finalizedSimilarityFeatureMap,
                options.finalized_similarity_ab_output,
                "finalized similarity", "similarity",
                keyframeIndexLoaded ? &keyframeIndex : nullptr,
                referenceFeatureCount, mapCamera,
                finalizedSimilarityAuditedObservations,
                finalizedSimilarityUpdateAssociations,
                sparseVoxelAuditEnabled
                    ? &finalizedSimilaritySparseVoxelAuditReport : nullptr)) {
            return false;
        }
        finalizedSimilarityUpdateCommitted = true;
        finalizedSimilarityUpdateLatencyMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - updateStartTime).count();
    } else if (finalizedSimilarityFeatureMap) {
        std::cout << "[visual-localization] finalized Sim(3) update skipped: "
                     "sparse RGB voxel audit did not pass" << std::endl;
    }
    std::cout << "[visual-localization] query finished: processed=" << processed
              << " belief_robot_id="
              << (beliefAdapter ? beliefAdapter->GetConfig().robot_id : "none")
              << " skipped_rgb=" << skippedRgb
              << " skipped_depth=" << skippedDepth
              << " deterministic_step="
              << (options.deterministic_step ? 1 : 0)
              << " backend_synchronized_frames="
              << backendSynchronizedFrames
              << " backend_unsynchronized_frames="
              << backendUnsynchronizedFrames
              << " backend_wait_total_ms=" << backendWaitTotalMs
              << " backend_max_remaining_keyframes="
              << backendMaximumRemainingKeyframes
              << " backend_max_remaining_loop_keyframes="
              << backendMaximumRemainingLoopKeyframes
              << " prior_accepted=" << priorAcceptedCount
              << " projection_attempted="
              << projectionTrackingAttemptedCount
              << " projection_used=" << projectionTrackingUsedCount
              << " temporal_first=" << (temporalFirst ? 1 : 0)
              << " native_map_backend=" << (nativeMapBackendEnabled ? 1 : 0)
              << " global_retrieval_interval=" << globalRetrievalInterval
              << " recovery_retrieval_every_frame=" << legacyRecoveryRetrievalEveryFrame
              << " bounded_temporal_refresh=" << boundedTemporalRefresh
              << " global_retrieval_runs=" << globalRetrievalRunCount
              << " global_retrieval_skipped=" << globalRetrievalSkippedCount
              << " temporal_attempted=" << temporalTrackingAttemptedCount
              << " temporal_used=" << temporalTrackingUsedCount
              << " aligned_fallback=" << alignedFallbackCount
              << " provisional_aligned_fallback="
              << provisionalAlignedFallbackCount
              << " validated_similarity_fallback="
              << validatedSimilarityFallbackFrames
              << " local_fallback=" << localFallbackCount
              << " no_pose=" << noPoseCount
              << " reference_support_update_rejected="
              << referenceSupportUpdateRejectedCount
              << " state_transitions=" << stateTransitions
              << " bridge_anchors_accepted=" << bridgeAcceptedAnchors
              << " bridge_anchors_rejected=" << bridgeRejectedAnchors
              << " bridge_stable_frames=" << bridgeStableFrames
              << " bridge_scale_observable_frames="
              << bridgeScaleObservableFrames
              << " bridge_scale_validated_frames="
              << bridgeScaleValidatedFrames
              << " bridge_generation=" << bridge.Generation()
              << " bridge_generation_resets=" << bridgeGenerationResets
              << " local_map_resets=" << localMapResets
              << " coordinate_reset_events=" << coordinateResetEvents
              << " map_replacement_events=" << mapReplacementEvents
              << " active_map_rebuild_events=" << activeMapRebuildEvents
              << " coordinate_revision_events=" << coordinateRevisionEvents
              << " initial_keyframe_changes=" << initialKeyframeChanges
              << " visual_recovery_resets=" << visualRecoveryResets
              << " pose_jump_resets=" << poseJumpResets
              << " snapshot_reset_events=" << snapshotResetEvents
              << " metric_scale_reset_events=" << metricScaleResetEvents
              << " imu_ba2_reset_events=" << imuBa2ResetEvents
              << " atlas_reference_invalidation_events="
              << atlasReferenceInvalidationEvents
              << " metric_ready_frames=" << metricReadyFrames
              << " imu_initialized_frames=" << imuInitializedFrames
              << " imu_ba1_frames=" << imuBa1Frames
              << " imu_ba2_frames=" << imuBa2Frames
              << " imu_ba2_coordinate_resets=" << imuBa2CoordinateResets
              << " slam_recovery_bridge_resets="
              << slamRecoveryBridgeResets
              << " slam_pose_jump_bridge_resets="
              << slamPoseJumpBridgeResets
              << " global_pose_prior_queued=" << globalPosePriorQueued
              << " global_pose_prior_rejected=" << globalPosePriorRejected
              << " global_pose_prior_consumed="
              << globalPosePriorConsumed
              << " global_pose_prior_accepted_by_tracking="
              << globalPosePriorAcceptedByTracking
              << " global_pose_prior_optimized="
              << globalPosePriorOptimized
              << " global_pose_prior_applied="
              << globalPosePriorApplied
              << " global_pose_prior_temporal_rejected="
              << globalPosePriorTemporalRejected
              << " pnp_slam_consistency_rejected="
              << pnpSlamConsistencyRejected
              << " relative_map_constraint_queued="
              << relativeConstraintQueued
              << " online_map_observations_queued=" << onlineMapObservationsQueued
              << " online_map_observations_rejected=" << onlineMapObservationsRejected
              << " online_map_vio_frames=" << onlineMapVioFrames
              << " relative_map_constraint_rejected="
              << relativeConstraintRejected
              << " relative_map_constraint_consumed="
              << relativeConstraintConsumed
              << " relative_map_constraint_accepted="
              << relativeConstraintAccepted
              << " relative_map_constraint_optimized="
              << relativeConstraintOptimized
              << " relative_map_constraint_applied="
              << relativeConstraintApplied
              << " relative_anchor_initializations="
              << relativeAnchorInitializations
              << " relative_anchor_refreshes="
              << relativeAnchorRefreshes
              << " relative_anchor_baseline_suppressed="
              << relativeAnchorBaselineSuppressed
              << " relative_map_constraint_recovery_attempted="
              << relativeConstraintRecoveryAttempted
              << " relative_map_constraint_recovery_applied="
              << relativeConstraintRecoveryApplied
              << " atlas_reference_installations="
              << atlasReferenceInstallations
              << " atlas_reference_invalidations="
              << atlasReferenceInvalidations
              << " fixed_scale_imu_bootstrap=" << (fixedScaleImuBootstrap ? 1 : 0)
              << " visual_metric_world_installations="
              << visualMetricWorldInstallations
              << " visual_metric_world_install_failures="
              << visualMetricWorldInstallFailures
              << " visual_metric_recovery_map_restart_attempts="
              << visualMetricRecoveryMapRestartAttempts
              << " visual_metric_recovery_map_restarts="
              << visualMetricRecoveryMapRestarts
              << " visual_metric_world_pending_imu_frames="
              << visualMetricWorldPendingImuFrames
              << " fixed_scale_imu_ready_transitions="
              << fixedScaleImuReadyTransitions
              << " fixed_scale_imu_attempts=" << fixedScaleImuAttempts
              << " fixed_scale_imu_rejections=" << fixedScaleImuRejections
              << " map_vio_accepted_frames=" << mapVioAcceptedFrames
              << " map_vio_rejected_frames=" << mapVioRejectedFrames
              << " map_vio_bootstrap_window_resets="
              << mapVioBootstrapWindowResets
              << " retrieval_requested_frames=" << retrievalRequestedCount
              << " retrieval_candidate_frames=" << retrievalCandidateCount
              << " retrieval_fallback_frames=" << retrievalFallbackCount
              << " keyframe_retrieval_attempted_frames="
              << keyframeRetrievalAttemptedCount
              << " keyframe_retrieval_candidate_frames="
              << keyframeRetrievalCandidateCount
              << " keyframe_retrieval_landmark_fallback_frames="
              << keyframeRetrievalFallbackCount
              << " bridge_state="
              << ORB_SLAM3::GlobalAnchorStateName(bridge.State())
              << " bridge_translation_rmse_m=" << bridge.TranslationRmseM()
              << " bridge_rotation_rmse_deg=" << bridge.RotationRmseDeg()
              << " bridge_scale_observable="
              << (bridge.ScaleObservable() ? 1 : 0)
              << " bridge_scale_validated="
              << (bridge.ScaleValidated() ? 1 : 0)
              << " bridge_estimated_scale=" << bridge.EstimatedScale()
              << " bridge_scale_mad=" << bridge.ScaleMad()
              << " bridge_scale_pairs=" << bridge.ScalePairCount()
              << " bridge_local_trajectory_span_m="
              << bridge.LocalTrajectorySpanM()
              << " bridge_prior_trajectory_span_m="
              << bridge.PriorTrajectorySpanM()
              << " session_local_anchor_refinement_enabled="
              << (sessionSubmapConfig.local_anchor_refinement ? 1 : 0)
              << " session_local_anchor_pose_graph_enabled="
              << (sessionSubmapConfig.local_anchor_pose_graph ? 1 : 0)
              << " session_local_anchor_ab_enabled="
              << (alternateSessionSubmaps ? 1 : 0)
              << " session_continuous_observations_enabled="
              << (options.session_continuous_observations ? 1 : 0)
              << " finalized_update_replay_enabled="
              << (finalizedBridgeReplayEnabled ? 1 : 0)
              << " map_update_type=" << (primaryUpdateAllowed ? "geometry" :
                    referenceMaintenanceCommitted ? "reference_maintenance" :
                    appearanceOnlyCommitted ? "appearance_only" : "geometry")
              << " reference_change_audit_report=" << referenceAuditPath
              << " reference_change_frames=" << referenceFramesPath
              << " reference_change_schema_revision=3"
              << " candidate_features_considered=" << postScanReferenceAudit.report.candidate_features_considered
              << " candidate_matched_evidence=" << postScanReferenceAudit.report.candidate_matched_evidence
              << " candidate_weak_miss_evidence=" << postScanReferenceAudit.report.candidate_weak_miss_evidence
              << " candidate_newly_verified=" << postScanReferenceMerge.reference_lifecycle.newly_verified
              << " maintenance_stage_map=" <<
                    (primaryUpdateAllowed && referenceMaintenanceCommitted
                        ? maintenanceStageOutput : "none")
              << " reference_change_audit_passed=" << (referenceMaintenanceCommitted ? 1 : 0)
              << " reference_change_evidence=" << postScanReferenceMerge.valid_observations
              << " reference_change_uncertain=" << postScanReferenceMerge.reference_lifecycle.became_uncertain
              << " reference_change_obsolete=" << postScanReferenceMerge.reference_lifecycle.became_obsolete
              << " reference_change_reactivated=" << postScanReferenceMerge.reference_lifecycle.reactivated
              << " reference_change_viewpoint_angle_deg=" << std::min(60.0f, options.lifecycle_max_viewpoint_angle_deg)
              << " reference_change_failures_to_uncertain=" << std::max(3, options.lifecycle_failures_to_uncertain)
              << " reference_change_failures_to_obsolete=" << std::max(8, options.lifecycle_failures_to_obsolete)
              << " reference_change_successes_to_reactivate=" << std::max(2, options.lifecycle_successes_to_reactivate)
              << " reference_change_minimum_frame_gap=" << std::max(5, options.lifecycle_minimum_failure_frame_gap)
              << " appearance_audit_report=" << appearanceAuditPath
              << " appearance_audit_passed=" << (appearanceAuditPassed ? 1 : 0)
              << " appearance_features_updated=" << postScanAppearanceMerge.appearance_update.features_refreshed
              << " appearance_descriptors_added="
              << postScanAppearanceMerge.appearance_update.descriptor_rows_added +
                 postScanAppearanceMerge.appearance_update.descriptor_rows_replaced
              << " appearance_validated_observations=" << postScanAppearanceAudit.observations.size()
              << " appearance_geometry_changes=" << postScanAppearanceMerge.geometry_updates
              << " post_scan_update_only_enabled="
              << (postScanOnlyMapUpdateMode ? 1 : 0)
              << " finalized_mapping_backends_idle="
              << (finalizedMappingBackendsIdle ? 1 : 0)
              << " finalized_remaining_local_keyframes="
              << finalizedLocalMappingRemainingKeyframes
              << " finalized_remaining_loop_keyframes="
              << finalizedLoopClosingRemainingKeyframes
              << " finalized_mapping_wait_ms="
              << finalizedLocalMappingWaitMs
              << " finalized_observation_capture_enabled="
              << (finalizedObservationCapture ? 1 : 0)
              << " finalized_observation_update_enabled="
              << (options.finalized_observation_update &&
                          !postScanOnlyMapUpdateMode ? 1 : 0)
              << " finalized_observation_rows="
              << finalizedExplorationObservations.size()
              << " finalized_observation_report_stable_frames="
              << finalizedExplorationObservationReport.stable_frames
              << " finalized_similarity_bridge_enabled="
              << (options.finalized_similarity_bridge ? 1 : 0)
              << " finalized_similarity_rmse_limit_m="
              << options.anchor_maximum_similarity_rmse_m
              << " finalized_local_mapping_idle="
              << (finalizedMappingBackendsIdle ? 1 : 0)
              << " finalized_local_mapping_remaining_keyframes="
              << finalizedLocalMappingRemainingKeyframes
              << " finalized_local_mapping_wait_ms="
              << finalizedLocalMappingWaitMs
              << " finalized_trajectory_frames="
              << finalizedReplayReport.finalized_trajectory_frames
              << " finalized_cached_frames="
              << finalizedReplayReport.cached_frames
              << " finalized_resolved_frames="
              << finalizedReplayReport.resolved_frames
              << " finalized_unresolved_frames="
              << finalizedReplayReport.unresolved_frames
              << " finalized_wrong_map_frames="
              << finalizedReplayReport.wrong_map_frames
              << " finalized_anchor_inputs="
              << finalizedReplayReport.anchor_inputs
              << " finalized_anchor_resolved="
              << finalizedReplayReport.anchor_resolved
              << " finalized_anchor_accepted="
              << finalizedReplayReport.anchor_accepted
              << " finalized_anchor_rejected="
              << finalizedReplayReport.anchor_rejected
              << " finalized_bridge_stable_frames="
              << finalizedReplayReport.bridge_stable_frames
              << " finalized_bridge_scale_validated_frames="
              << finalizedReplayReport.bridge_scale_validated_frames
              << " finalized_bridge_se3_consistent_frames="
              << finalizedReplayReport.bridge_se3_consistent_frames
              << " finalized_bridge_translation_failed_frames="
              << finalizedReplayReport.bridge_translation_failed_frames
              << " finalized_bridge_rotation_failed_frames="
              << finalizedReplayReport.bridge_rotation_failed_frames
              << " finalized_first_scale_validated_frame="
              << finalizedReplayReport.first_scale_validated_frame
              << " finalized_first_se3_consistent_frame="
              << finalizedReplayReport.first_se3_consistent_frame
              << " finalized_first_bridge_stable_frame="
              << finalizedReplayReport.first_bridge_stable_frame
              << " finalized_anchor_translation_rmse_p50_m="
              << finalizedReplayReport.anchor_translation_rmse_p50_m
              << " finalized_anchor_translation_rmse_max_m="
              << finalizedReplayReport.anchor_translation_rmse_max_m
              << " finalized_anchor_rotation_rmse_p50_deg="
              << finalizedReplayReport.anchor_rotation_rmse_p50_deg
              << " finalized_anchor_rotation_rmse_max_deg="
              << finalizedReplayReport.anchor_rotation_rmse_max_deg
              << " finalized_cached_observations="
              << finalizedReplayReport.cached_observations
              << " finalized_resolved_observations="
              << finalizedReplayReport.resolved_observations
              << " finalized_missing_landmark_observations="
              << finalizedReplayReport.missing_landmark_observations
              << " finalized_geometry_rejected_observations="
              << finalizedReplayReport.geometry_rejected_observations
              << " finalized_map_landmarks="
              << finalizedReplayReport.final_map_landmarks
              << " finalized_geometry_landmarks="
              << finalizedReplayReport.final_geometry_landmarks
              << " finalized_bridge_stable="
              << (finalizedReplayReport.final_bridge_stable ? 1 : 0)
              << " finalized_bridge_state="
              << ORB_SLAM3::GlobalAnchorStateName(
                     finalizedReplayReport.final_bridge_state)
              << " finalized_bridge_blocking_reason="
              << CsvSafe(finalizedReplayReport.final_bridge_blocking_reason)
              << " finalized_translation_rmse_m="
              << finalizedReplayReport.final_translation_rmse_m
              << " finalized_rotation_rmse_deg="
              << finalizedReplayReport.final_rotation_rmse_deg
              << " finalized_scale_observable="
              << (finalizedReplayReport.final_scale_observable ? 1 : 0)
              << " finalized_scale_validated="
              << (finalizedReplayReport.final_scale_validated ? 1 : 0)
              << " finalized_estimated_scale="
              << finalizedReplayReport.final_estimated_scale
              << " finalized_scale_mad="
              << finalizedReplayReport.final_scale_mad
              << " finalized_similarity_fit_valid="
              << (finalizedReplayReport.final_similarity_fit_valid ? 1 : 0)
              << " finalized_similarity_scale="
              << finalizedReplayReport.final_similarity_scale
              << " finalized_similarity_rmse_m="
              << finalizedReplayReport.final_similarity_rmse_m
              << " finalized_scale_pairs="
              << finalizedReplayReport.final_scale_pairs
              << " finalized_bridge_trace="
              << (finalizedBridgeTracePath.empty()
                      ? "none" : finalizedBridgeTracePath)
              << " finalized_similarity_ab_enabled="
              << (finalizedSimilaritySessionSubmaps ? 1 : 0)
              << " finalized_similarity_ab_shared_input_verified="
              << (finalizedSimilaritySharedInputVerified ? 1 : 0)
              << " finalized_similarity_ab_local_mapping_idle="
              << (finalizedSimilarityReplayReport.local_mapping_idle ? 1 : 0)
              << " finalized_similarity_ab_local_mapping_remaining_keyframes="
              << finalizedSimilarityReplayReport.
                     local_mapping_remaining_keyframes
              << " finalized_similarity_ab_local_mapping_wait_ms="
              << finalizedSimilarityReplayReport.local_mapping_wait_ms
              << " finalized_similarity_ab_trajectory_frames="
              << finalizedSimilarityReplayReport.finalized_trajectory_frames
              << " finalized_similarity_ab_cached_frames="
              << finalizedSimilarityReplayReport.cached_frames
              << " finalized_similarity_ab_resolved_frames="
              << finalizedSimilarityReplayReport.resolved_frames
              << " finalized_similarity_ab_unresolved_frames="
              << finalizedSimilarityReplayReport.unresolved_frames
              << " finalized_similarity_ab_wrong_map_frames="
              << finalizedSimilarityReplayReport.wrong_map_frames
              << " finalized_similarity_ab_anchor_inputs="
              << finalizedSimilarityReplayReport.anchor_inputs
              << " finalized_similarity_ab_anchor_resolved="
              << finalizedSimilarityReplayReport.anchor_resolved
              << " finalized_similarity_ab_anchor_accepted="
              << finalizedSimilarityReplayReport.anchor_accepted
              << " finalized_similarity_ab_anchor_rejected="
              << finalizedSimilarityReplayReport.anchor_rejected
              << " finalized_similarity_ab_bridge_stable_frames="
              << finalizedSimilarityReplayReport.bridge_stable_frames
              << " finalized_similarity_ab_bridge_scale_validated_frames="
              << finalizedSimilarityReplayReport.
                     bridge_scale_validated_frames
              << " finalized_similarity_ab_bridge_se3_consistent_frames="
              << finalizedSimilarityReplayReport.bridge_se3_consistent_frames
              << " finalized_similarity_ab_bridge_translation_failed_frames="
              << finalizedSimilarityReplayReport.
                     bridge_translation_failed_frames
              << " finalized_similarity_ab_bridge_rotation_failed_frames="
              << finalizedSimilarityReplayReport.
                     bridge_rotation_failed_frames
              << " finalized_similarity_ab_first_scale_validated_frame="
              << finalizedSimilarityReplayReport.first_scale_validated_frame
              << " finalized_similarity_ab_first_se3_consistent_frame="
              << finalizedSimilarityReplayReport.first_se3_consistent_frame
              << " finalized_similarity_ab_first_bridge_stable_frame="
              << finalizedSimilarityReplayReport.first_bridge_stable_frame
              << " finalized_similarity_ab_anchor_translation_rmse_p50_m="
              << finalizedSimilarityReplayReport.
                     anchor_translation_rmse_p50_m
              << " finalized_similarity_ab_anchor_translation_rmse_max_m="
              << finalizedSimilarityReplayReport.
                     anchor_translation_rmse_max_m
              << " finalized_similarity_ab_anchor_rotation_rmse_p50_deg="
              << finalizedSimilarityReplayReport.
                     anchor_rotation_rmse_p50_deg
              << " finalized_similarity_ab_anchor_rotation_rmse_max_deg="
              << finalizedSimilarityReplayReport.
                     anchor_rotation_rmse_max_deg
              << " finalized_similarity_ab_cached_observations="
              << finalizedSimilarityReplayReport.cached_observations
              << " finalized_similarity_ab_resolved_observations="
              << finalizedSimilarityReplayReport.resolved_observations
              << " finalized_similarity_ab_missing_landmark_observations="
              << finalizedSimilarityReplayReport.
                     missing_landmark_observations
              << " finalized_similarity_ab_geometry_rejected_observations="
              << finalizedSimilarityReplayReport.
                     geometry_rejected_observations
              << " finalized_similarity_ab_map_landmarks="
              << finalizedSimilarityReplayReport.final_map_landmarks
              << " finalized_similarity_ab_geometry_landmarks="
              << finalizedSimilarityReplayReport.final_geometry_landmarks
              << " finalized_similarity_ab_bridge_stable="
              << (finalizedSimilarityReplayReport.final_bridge_stable ? 1 : 0)
              << " finalized_similarity_ab_bridge_state="
              << ORB_SLAM3::GlobalAnchorStateName(
                     finalizedSimilarityReplayReport.final_bridge_state)
              << " finalized_similarity_ab_bridge_blocking_reason="
              << CsvSafe(finalizedSimilarityReplayReport.
                             final_bridge_blocking_reason)
              << " finalized_similarity_ab_translation_rmse_m="
              << finalizedSimilarityReplayReport.final_translation_rmse_m
              << " finalized_similarity_ab_rotation_rmse_deg="
              << finalizedSimilarityReplayReport.final_rotation_rmse_deg
              << " finalized_similarity_ab_scale_observable="
              << (finalizedSimilarityReplayReport.final_scale_observable
                      ? 1 : 0)
              << " finalized_similarity_ab_scale_validated="
              << (finalizedSimilarityReplayReport.final_scale_validated
                      ? 1 : 0)
              << " finalized_similarity_ab_estimated_scale="
              << finalizedSimilarityReplayReport.final_estimated_scale
              << " finalized_similarity_ab_scale_mad="
              << finalizedSimilarityReplayReport.final_scale_mad
              << " finalized_similarity_ab_similarity_fit_valid="
              << (finalizedSimilarityReplayReport.final_similarity_fit_valid
                      ? 1 : 0)
              << " finalized_similarity_ab_similarity_scale="
              << finalizedSimilarityReplayReport.final_similarity_scale
              << " finalized_similarity_ab_similarity_rmse_m="
              << finalizedSimilarityReplayReport.final_similarity_rmse_m
              << " finalized_similarity_ab_scale_pairs="
              << finalizedSimilarityReplayReport.final_scale_pairs
              << " finalized_similarity_ab_bridge_trace="
              << (finalizedSimilarityBridgeTracePath.empty()
                      ? "none" : finalizedSimilarityBridgeTracePath)
              << " lifecycle_updates_enabled="
              << (options.lifecycle_updates ? 1 : 0)
              << " lifecycle_update_target=" << lifecycleUpdateTarget
              << " lifecycle_update_phase=scan_end"
              << " lifecycle_staged_map_targets="
              << pendingLifecycleTargets.size()
              << " lifecycle_staged_evidence_applications="
              << deferredLifecycleEvidenceCount
              << " lifecycle_committed_map_targets="
              << committedLifecycleMapTargets
              << " lifecycle_committed_evidence_applications="
              << committedLifecycleEvidenceCount
              << " lifecycle_commit_allowed="
              << (queryUpdateEnabled && primaryUpdateAllowed ? 1 : 0)
              << " lifecycle_viewpoint_gate_enabled="
              << (lifecycleConfig.require_viewpoint_compatibility ? 1 : 0)
              << " lifecycle_max_viewpoint_angle_deg="
              << lifecycleConfig.maximum_viewpoint_angle_deg
              << " lifecycle_viewpoint_ab_enabled="
              << (lifecycleViewpointAbMap ? 1 : 0)
              << " lifecycle_viewpoint_ab_gate_enabled="
              << (lifecycleViewpointAbMap &&
                          lifecycleViewpointAbConfig.
                              require_viewpoint_compatibility
                      ? 1 : 0)
              << " localization_ab_arms=" << localizationAbArms.size()
              << " localization_ab_rng_isolated="
              << (!localizationAbArms.empty() ? 1 : 0)
              << " localization_ab_report="
              << (options.localization_ab_report.empty()
                      ? "none" : options.localization_ab_report)
              << " reference_first_localization_enabled="
              << (options.reference_first_localization ? 1 : 0)
              << " reference_first_fallback_label="
              << (options.reference_first_localization
                      ? localizationFallbackArm.spec.label : "none")
              << " reference_first_fallback_attempted="
              << localizationFallbackArm.attempted_frames
              << " reference_first_fallback_solved="
              << localizationFallbackArm.solved_frames
              << " reference_first_fallback_accepted="
              << localizationFallbackArm.accepted_frames
              << " landmark_geometry_gate_enabled="
              << (landmarkGeometryConfig.enabled ? 1 : 0)
              << " fallback_geometry_input="
              << fallbackGeometryTotals.input_landmarks
              << " fallback_geometry_non_null="
              << fallbackGeometryTotals.non_null_landmarks
              << " fallback_geometry_null_slots="
              << fallbackGeometryTotals.null_landmark_slots
              << " fallback_geometry_accepted="
              << fallbackGeometryTotals.accepted_landmarks
              << " fallback_geometry_rejected_invalid="
              << fallbackGeometryTotals.rejected_invalid_landmark
              << " fallback_geometry_rejected_nonfinite="
              << fallbackGeometryTotals.rejected_nonfinite_position
              << " fallback_geometry_rejected_observations="
              << fallbackGeometryTotals.rejected_insufficient_observations
              << " fallback_geometry_rejected_parallax="
              << fallbackGeometryTotals.rejected_insufficient_parallax
              << " fallback_geometry_rejected_distance="
              << fallbackGeometryTotals.rejected_distance_outlier
              << " fallback_geometry_distance_groups="
              << fallbackGeometryTotals.distance_groups_evaluated
              << " fallback_geometry_distance_observations_rejected="
              << fallbackGeometryTotals.distance_observations_rejected
              << " submap_stored=" << sessionSubmapReport.stored_observations
              << " submap_committed="
              << sessionSubmapReport.committed_observations
              << " submap_segments_committed="
              << sessionSubmapReport.segments_committed
              << " submap_segments_rejected_short="
              << sessionSubmapReport.segments_rejected_short
              << " submap_segments_rejected_quality="
              << sessionSubmapReport.segments_rejected_quality
              << " submap_local_anchor_controls="
              << sessionSubmapReport.local_anchor_control_points
              << " submap_local_anchor_controls_smoothed="
              << sessionSubmapReport.local_anchor_controls_smoothed
              << " submap_segments_locally_refined="
              << sessionSubmapReport.segments_locally_refined
              << " submap_observations_local_anchor_controls="
              << sessionSubmapReport.observations_using_local_anchor_controls
              << " submap_observations_locally_refined="
              << sessionSubmapReport.observations_locally_refined
              << " submap_observations_segment_transform="
              << sessionSubmapReport.observations_using_segment_transform
              << " submap_observations_local_anchor_limited="
              << sessionSubmapReport.observations_local_anchor_limited
              << " submap_local_anchor_correction_max_m="
              << sessionSubmapReport.maximum_local_anchor_correction_m
              << " submap_local_anchor_correction_max_deg="
              << sessionSubmapReport.maximum_local_anchor_correction_deg
              << " submap_local_anchor_smoothing_max_m="
              << sessionSubmapReport.maximum_local_anchor_smoothing_m
              << " submap_local_anchor_smoothing_max_deg="
              << sessionSubmapReport.maximum_local_anchor_smoothing_deg
              << " sparse_voxel_audit_enabled="
              << (sparseVoxelAuditEnabled ? 1 : 0)
              << " sparse_voxel_audit_passed="
              << (sparseVoxelAuditPassed ? 1 : 0)
              << " sparse_voxel_input="
              << sparseVoxelAuditReport.input_observations
              << " sparse_voxel_valid="
              << sparseVoxelAuditReport.valid_observations
              << " sparse_voxel_duplicate="
              << sparseVoxelAuditReport.duplicate_observations
              << " sparse_voxel_tracks="
              << sparseVoxelAuditReport.candidate_tracks
              << " sparse_voxel_tracks_accepted="
              << sparseVoxelAuditReport.tracks_accepted
              << " sparse_voxel_tracks_rejected_short="
              << sparseVoxelAuditReport.tracks_rejected_short
              << " sparse_voxel_tracks_rejected_geometry="
              << sparseVoxelAuditReport.tracks_rejected_geometry
              << " sparse_voxel_tracks_rejected_residual="
              << sparseVoxelAuditReport.tracks_rejected_residual
              << " sparse_voxel_tracks_rejected_descriptor="
              << sparseVoxelAuditReport.tracks_rejected_descriptor
              << " sparse_voxel_tracks_rejected_uncertainty="
              << sparseVoxelAuditReport.tracks_rejected_uncertainty
              << " sparse_voxel_tracks_rejected_view="
              << sparseVoxelAuditReport.tracks_rejected_view
              << " sparse_voxel_position_uncertainty_samples="
              << sparseVoxelAuditReport.position_uncertainty.sample_count
              << " sparse_voxel_position_uncertainty_p50_m="
              << sparseVoxelAuditReport.position_uncertainty.p50_m
              << " sparse_voxel_position_uncertainty_p95_m="
              << sparseVoxelAuditReport.position_uncertainty.p95_m
              << " sparse_voxel_position_uncertainty_max_m="
              << sparseVoxelAuditReport.position_uncertainty.maximum_m
              << " sparse_voxel_local_uncertainty_samples="
              << sparseVoxelAuditReport.local_position_uncertainty.sample_count
              << " sparse_voxel_local_uncertainty_p50_m="
              << sparseVoxelAuditReport.local_position_uncertainty.p50_m
              << " sparse_voxel_local_uncertainty_p95_m="
              << sparseVoxelAuditReport.local_position_uncertainty.p95_m
              << " sparse_voxel_local_uncertainty_max_m="
              << sparseVoxelAuditReport.local_position_uncertainty.maximum_m
              << " sparse_voxel_bridge_translation_uncertainty_samples="
              << sparseVoxelAuditReport.bridge_translation_uncertainty.sample_count
              << " sparse_voxel_bridge_translation_uncertainty_p50_m="
              << sparseVoxelAuditReport.bridge_translation_uncertainty.p50_m
              << " sparse_voxel_bridge_translation_uncertainty_p95_m="
              << sparseVoxelAuditReport.bridge_translation_uncertainty.p95_m
              << " sparse_voxel_bridge_translation_uncertainty_max_m="
              << sparseVoxelAuditReport.bridge_translation_uncertainty.maximum_m
              << " sparse_voxel_bridge_rotation_uncertainty_samples="
              << sparseVoxelAuditReport.bridge_rotation_uncertainty.sample_count
              << " sparse_voxel_bridge_rotation_uncertainty_p50_m="
              << sparseVoxelAuditReport.bridge_rotation_uncertainty.p50_m
              << " sparse_voxel_bridge_rotation_uncertainty_p95_m="
              << sparseVoxelAuditReport.bridge_rotation_uncertainty.p95_m
              << " sparse_voxel_bridge_rotation_uncertainty_max_m="
              << sparseVoxelAuditReport.bridge_rotation_uncertainty.maximum_m
              << " sparse_voxel_track_max_uncertainty_samples="
              << sparseVoxelAuditReport.track_max_position_uncertainty.sample_count
              << " sparse_voxel_track_max_uncertainty_p50_m="
              << sparseVoxelAuditReport.track_max_position_uncertainty.p50_m
              << " sparse_voxel_track_max_uncertainty_p95_m="
              << sparseVoxelAuditReport.track_max_position_uncertainty.p95_m
              << " sparse_voxel_track_max_uncertainty_max_m="
              << sparseVoxelAuditReport.track_max_position_uncertainty.maximum_m
              << " sparse_voxel_qualified_voxels="
              << sparseVoxelAuditReport.qualified_voxels
              << " sparse_voxel_overlap_voxels="
              << sparseVoxelAuditReport.reference_overlap_voxels
              << " sparse_voxel_overlap_ratio="
              << sparseVoxelAuditReport.reference_overlap_ratio
              << " sparse_voxel_accepted="
              << sparseVoxelAuditReport.accepted_observations
              << " sparse_voxel_isolated="
              << sparseVoxelAuditReport.isolated_observations
              << " joint_segment_gate_ab_enabled="
              << (!options.sparse_voxel_segment_ab_output.empty() ? 1 : 0)
              << " joint_segment_gate_max_anchor_age_frames="
              << options.sparse_voxel_segment_max_anchor_age_frames
              << " joint_segment_gate_min_overlap_voxels="
              << options.sparse_voxel_segment_min_overlap_voxels
              << " joint_segment_gate_min_overlap_ratio="
              << options.sparse_voxel_segment_min_overlap_ratio
              << " joint_segment_gate_audit_passed="
              << (jointGateAuditPassed ? 1 : 0)
              << " joint_segment_gate_global_overlap_passed="
              << (jointGateAuditReport.reference_overlap_passed ? 1 : 0)
              << " joint_segment_gate_tracks_accepted="
              << jointGateAuditReport.tracks_accepted
              << " joint_segment_gate_qualified_voxels="
              << jointGateAuditReport.qualified_voxels
              << " joint_segment_gate_global_overlap_voxels="
              << jointGateAuditReport.reference_overlap_voxels
              << " joint_segment_gate_global_overlap_ratio="
              << jointGateAuditReport.reference_overlap_ratio
              << " joint_segment_gate_candidate_segments="
              << jointGateAuditReport.candidate_segments
              << " joint_segment_gate_accepted_segments="
              << jointGateAuditReport.accepted_segments
              << " joint_segment_gate_rejected_anchor_age="
              << jointGateAuditReport.segments_rejected_anchor_age
              << " joint_segment_gate_rejected_missing_anchor_age="
              << jointGateAuditReport.segments_rejected_missing_anchor_age
              << " joint_segment_gate_rejected_overlap_count="
              << jointGateAuditReport.segments_rejected_overlap_count
              << " joint_segment_gate_rejected_overlap_ratio="
              << jointGateAuditReport.segments_rejected_overlap_ratio
              << " joint_segment_gate_accepted_observations="
              << jointGateAuditReport.accepted_observations
              << " joint_segment_gate_isolated_observations="
              << jointGateAuditReport.isolated_observations
              << " ab_session_local_anchor_refinement_enabled="
              << (alternateSessionSubmaps
                      ? (!sessionSubmapConfig.local_anchor_refinement ? 1 : 0)
                      : 0)
              << " ab_session_local_anchor_pose_graph_enabled="
              << (alternateSessionSubmaps
                      ? (!sessionSubmapConfig.local_anchor_refinement
                             ? sessionSubmapConfig.local_anchor_pose_graph
                             : false)
                      : false)
              << " ab_submap_stored="
              << alternateSessionSubmapReport.stored_observations
              << " ab_submap_local_anchor_controls="
              << alternateSessionSubmapReport.local_anchor_control_points
              << " ab_submap_local_anchor_controls_smoothed="
              << alternateSessionSubmapReport.local_anchor_controls_smoothed
              << " ab_submap_observations_local_anchor_controls="
              << alternateSessionSubmapReport.
                     observations_using_local_anchor_controls
              << " ab_submap_observations_locally_refined="
              << alternateSessionSubmapReport.observations_locally_refined
              << " ab_submap_observations_local_anchor_limited="
              << alternateSessionSubmapReport.observations_local_anchor_limited
              << " ab_submap_local_anchor_correction_max_m="
              << alternateSessionSubmapReport.
                     maximum_local_anchor_correction_m
              << " ab_submap_local_anchor_correction_max_deg="
              << alternateSessionSubmapReport.
                     maximum_local_anchor_correction_deg
              << " ab_submap_local_anchor_smoothing_max_m="
              << alternateSessionSubmapReport.
                     maximum_local_anchor_smoothing_m
              << " ab_submap_local_anchor_smoothing_max_deg="
              << alternateSessionSubmapReport.
                     maximum_local_anchor_smoothing_deg
              << " ab_sparse_voxel_audit_passed="
              << (alternateSparseVoxelAuditPassed ? 1 : 0)
              << " ab_sparse_voxel_tracks_accepted="
              << alternateSparseVoxelAuditReport.tracks_accepted
              << " ab_sparse_voxel_tracks_rejected_residual="
              << alternateSparseVoxelAuditReport.tracks_rejected_residual
              << " ab_sparse_voxel_tracks_rejected_uncertainty="
              << alternateSparseVoxelAuditReport.tracks_rejected_uncertainty
              << " ab_sparse_voxel_position_uncertainty_p50_m="
              << alternateSparseVoxelAuditReport.position_uncertainty.p50_m
              << " ab_sparse_voxel_position_uncertainty_p95_m="
              << alternateSparseVoxelAuditReport.position_uncertainty.p95_m
              << " ab_sparse_voxel_position_uncertainty_max_m="
              << alternateSparseVoxelAuditReport.position_uncertainty.maximum_m
              << " ab_sparse_voxel_qualified_voxels="
              << alternateSparseVoxelAuditReport.qualified_voxels
              << " ab_sparse_voxel_overlap_voxels="
              << alternateSparseVoxelAuditReport.reference_overlap_voxels
              << " ab_sparse_voxel_overlap_ratio="
              << alternateSparseVoxelAuditReport.reference_overlap_ratio
              << " ab_sparse_voxel_accepted="
              << alternateSparseVoxelAuditReport.accepted_observations
              << " finalized_similarity_ab_submap_stored="
              << finalizedSimilaritySessionSubmapReport.stored_observations
              << " finalized_similarity_ab_submap_committed="
              << finalizedSimilaritySessionSubmapReport.committed_observations
              << " finalized_similarity_ab_submap_segments_committed="
              << finalizedSimilaritySessionSubmapReport.segments_committed
              << " finalized_similarity_ab_submap_segments_rejected_short="
              << finalizedSimilaritySessionSubmapReport.
                     segments_rejected_short
              << " finalized_similarity_ab_submap_segments_rejected_quality="
              << finalizedSimilaritySessionSubmapReport.
                     segments_rejected_quality
              << " finalized_similarity_ab_submap_local_anchor_controls="
              << finalizedSimilaritySessionSubmapReport.
                     local_anchor_control_points
              << " finalized_similarity_ab_submap_local_anchor_controls_smoothed="
              << finalizedSimilaritySessionSubmapReport.
                     local_anchor_controls_smoothed
              << " finalized_similarity_ab_submap_segments_locally_refined="
              << finalizedSimilaritySessionSubmapReport.
                     segments_locally_refined
              << " finalized_similarity_ab_submap_observations_local_anchor_controls="
              << finalizedSimilaritySessionSubmapReport.
                     observations_using_local_anchor_controls
              << " finalized_similarity_ab_submap_observations_locally_refined="
              << finalizedSimilaritySessionSubmapReport.
                     observations_locally_refined
              << " finalized_similarity_ab_submap_observations_segment_transform="
              << finalizedSimilaritySessionSubmapReport.
                     observations_using_segment_transform
              << " finalized_similarity_ab_submap_observations_local_anchor_limited="
              << finalizedSimilaritySessionSubmapReport.
                     observations_local_anchor_limited
              << " finalized_similarity_ab_submap_local_anchor_correction_max_m="
              << finalizedSimilaritySessionSubmapReport.
                     maximum_local_anchor_correction_m
              << " finalized_similarity_ab_submap_local_anchor_correction_max_deg="
              << finalizedSimilaritySessionSubmapReport.
                     maximum_local_anchor_correction_deg
              << " finalized_similarity_ab_submap_local_anchor_smoothing_max_m="
              << finalizedSimilaritySessionSubmapReport.
                     maximum_local_anchor_smoothing_m
              << " finalized_similarity_ab_submap_local_anchor_smoothing_max_deg="
              << finalizedSimilaritySessionSubmapReport.
                     maximum_local_anchor_smoothing_deg
              << " finalized_similarity_ab_sparse_voxel_audit_passed="
              << (finalizedSimilaritySparseVoxelAuditPassed ? 1 : 0)
              << " finalized_similarity_ab_sparse_voxel_input="
              << finalizedSimilaritySparseVoxelAuditReport.input_observations
              << " finalized_similarity_ab_sparse_voxel_valid="
              << finalizedSimilaritySparseVoxelAuditReport.valid_observations
              << " finalized_similarity_ab_sparse_voxel_duplicate="
              << finalizedSimilaritySparseVoxelAuditReport.
                     duplicate_observations
              << " finalized_similarity_ab_sparse_voxel_tracks="
              << finalizedSimilaritySparseVoxelAuditReport.candidate_tracks
              << " finalized_similarity_ab_sparse_voxel_tracks_accepted="
              << finalizedSimilaritySparseVoxelAuditReport.tracks_accepted
              << " finalized_similarity_ab_sparse_voxel_tracks_rejected_short="
              << finalizedSimilaritySparseVoxelAuditReport.
                     tracks_rejected_short
              << " finalized_similarity_ab_sparse_voxel_tracks_rejected_geometry="
              << finalizedSimilaritySparseVoxelAuditReport.
                     tracks_rejected_geometry
              << " finalized_similarity_ab_sparse_voxel_tracks_rejected_residual="
              << finalizedSimilaritySparseVoxelAuditReport.
                     tracks_rejected_residual
              << " finalized_similarity_ab_sparse_voxel_tracks_rejected_descriptor="
              << finalizedSimilaritySparseVoxelAuditReport.
                     tracks_rejected_descriptor
              << " finalized_similarity_ab_sparse_voxel_tracks_rejected_uncertainty="
              << finalizedSimilaritySparseVoxelAuditReport.
                     tracks_rejected_uncertainty
              << " finalized_similarity_ab_sparse_voxel_tracks_rejected_view="
              << finalizedSimilaritySparseVoxelAuditReport.
                     tracks_rejected_view
              << " finalized_similarity_ab_sparse_voxel_position_uncertainty_samples="
              << finalizedSimilaritySparseVoxelAuditReport.
                     position_uncertainty.sample_count
              << " finalized_similarity_ab_sparse_voxel_position_uncertainty_p50_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     position_uncertainty.p50_m
              << " finalized_similarity_ab_sparse_voxel_position_uncertainty_p95_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     position_uncertainty.p95_m
              << " finalized_similarity_ab_sparse_voxel_position_uncertainty_max_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     position_uncertainty.maximum_m
              << " finalized_similarity_ab_sparse_voxel_local_uncertainty_samples="
              << finalizedSimilaritySparseVoxelAuditReport.
                     local_position_uncertainty.sample_count
              << " finalized_similarity_ab_sparse_voxel_local_uncertainty_p50_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     local_position_uncertainty.p50_m
              << " finalized_similarity_ab_sparse_voxel_local_uncertainty_p95_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     local_position_uncertainty.p95_m
              << " finalized_similarity_ab_sparse_voxel_local_uncertainty_max_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     local_position_uncertainty.maximum_m
              << " finalized_similarity_ab_sparse_voxel_bridge_translation_uncertainty_samples="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_translation_uncertainty.sample_count
              << " finalized_similarity_ab_sparse_voxel_bridge_translation_uncertainty_p50_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_translation_uncertainty.p50_m
              << " finalized_similarity_ab_sparse_voxel_bridge_translation_uncertainty_p95_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_translation_uncertainty.p95_m
              << " finalized_similarity_ab_sparse_voxel_bridge_translation_uncertainty_max_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_translation_uncertainty.maximum_m
              << " finalized_similarity_ab_sparse_voxel_bridge_rotation_uncertainty_samples="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_rotation_uncertainty.sample_count
              << " finalized_similarity_ab_sparse_voxel_bridge_rotation_uncertainty_p50_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_rotation_uncertainty.p50_m
              << " finalized_similarity_ab_sparse_voxel_bridge_rotation_uncertainty_p95_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_rotation_uncertainty.p95_m
              << " finalized_similarity_ab_sparse_voxel_bridge_rotation_uncertainty_max_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     bridge_rotation_uncertainty.maximum_m
              << " finalized_similarity_ab_sparse_voxel_track_max_uncertainty_samples="
              << finalizedSimilaritySparseVoxelAuditReport.
                     track_max_position_uncertainty.sample_count
              << " finalized_similarity_ab_sparse_voxel_track_max_uncertainty_p50_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     track_max_position_uncertainty.p50_m
              << " finalized_similarity_ab_sparse_voxel_track_max_uncertainty_p95_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     track_max_position_uncertainty.p95_m
              << " finalized_similarity_ab_sparse_voxel_track_max_uncertainty_max_m="
              << finalizedSimilaritySparseVoxelAuditReport.
                     track_max_position_uncertainty.maximum_m
              << " finalized_similarity_ab_sparse_voxel_qualified_voxels="
              << finalizedSimilaritySparseVoxelAuditReport.qualified_voxels
              << " finalized_similarity_ab_sparse_voxel_overlap_voxels="
              << finalizedSimilaritySparseVoxelAuditReport.
                     reference_overlap_voxels
              << " finalized_similarity_ab_sparse_voxel_overlap_ratio="
              << finalizedSimilaritySparseVoxelAuditReport.
                     reference_overlap_ratio
              << " finalized_similarity_ab_sparse_voxel_accepted="
              << finalizedSimilaritySparseVoxelAuditReport.
                     accepted_observations
              << " finalized_similarity_ab_sparse_voxel_isolated="
              << finalizedSimilaritySparseVoxelAuditReport.
                     isolated_observations
              << " report=" << reportPath
              << " query_elapsed_ms=" << queryElapsedMs;
    if (queryUpdateEnabled) {
        std::cout << " update_candidates=" << updateObservations.size()
                  << " update_audited=" << auditedObservations.size()
                  << " update_valid=" << updateReport.valid_observations
                  << " update_existing=" << updateReport.matched_existing_features
                  << " update_confirmed=" << updateReport.confirmed_features
                  << " update_pending=" << updateReport.pending_clusters
                  << " update_capacity_rejections="
                  << updateReport.capacity_rejections
                  << " update_output=" << primaryUpdateOutput
                  << " update_committed=" << (updateCommitted ? "yes" : "no");
    }
    if (lifecycleViewpointAbMap) {
        std::cout << " lifecycle_viewpoint_ab_update_candidates="
                  << updateObservations.size()
                  << " lifecycle_viewpoint_ab_update_audited="
                  << auditedObservations.size()
                  << " lifecycle_viewpoint_ab_update_valid="
                  << lifecycleViewpointAbUpdateReport.valid_observations
                  << " lifecycle_viewpoint_ab_update_existing="
                  << lifecycleViewpointAbUpdateReport.
                         matched_existing_features
                  << " lifecycle_viewpoint_ab_update_confirmed="
                  << lifecycleViewpointAbUpdateReport.confirmed_features
                  << " lifecycle_viewpoint_ab_update_output="
                  << options.lifecycle_viewpoint_ab_output
                  << " lifecycle_viewpoint_ab_update_committed="
                  << (lifecycleViewpointAbUpdateCommitted ? "yes" : "no");
    }
    if (alternateFeatureMap) {
        std::cout << " ab_update_candidates="
                  << alternateUpdateObservations.size()
                  << " ab_update_audited="
                  << alternateAuditedObservations.size()
                  << " ab_update_valid="
                  << alternateUpdateReport.valid_observations
                  << " ab_update_existing="
                  << alternateUpdateReport.matched_existing_features
                  << " ab_update_confirmed="
                  << alternateUpdateReport.confirmed_features
                  << " ab_update_pending="
                  << alternateUpdateReport.pending_clusters
                  << " ab_update_capacity_rejections="
                  << alternateUpdateReport.capacity_rejections
                  << " ab_update_output="
                  << options.session_local_anchor_ab_output
                  << " ab_update_committed="
                  << (alternateUpdateCommitted ? "yes" : "no");
    }
    if (jointGateFeatureMap) {
        std::cout << " joint_update_candidates="
                  << updateObservations.size()
                  << " joint_update_audited="
                  << jointGateAuditedObservations.size()
                  << " joint_update_valid="
                  << jointGateUpdateReport.valid_observations
                  << " joint_update_existing="
                  << jointGateUpdateReport.matched_existing_features
                  << " joint_update_confirmed="
                  << jointGateUpdateReport.confirmed_features
                  << " joint_update_pending="
                  << jointGateUpdateReport.pending_clusters
                  << " joint_update_capacity_rejections="
                  << jointGateUpdateReport.capacity_rejections
                  << " joint_update_output="
                  << options.sparse_voxel_segment_ab_output
                  << " joint_update_committed="
                  << (jointGateUpdateCommitted ? "yes" : "no");
    }
    if (finalizedSimilarityFeatureMap) {
        std::cout
            << " finalized_similarity_ab_update_candidates="
            << finalizedSimilarityUpdateObservations.size()
            << " finalized_similarity_ab_update_audited="
            << finalizedSimilarityAuditedObservations.size()
            << " finalized_similarity_ab_update_valid="
            << finalizedSimilarityUpdateReport.valid_observations
            << " finalized_similarity_ab_update_existing="
            << finalizedSimilarityUpdateReport.matched_existing_features
            << " finalized_similarity_ab_update_confirmed="
            << finalizedSimilarityUpdateReport.confirmed_features
            << " finalized_similarity_ab_update_pending="
            << finalizedSimilarityUpdateReport.pending_clusters
            << " finalized_similarity_ab_update_capacity_rejections="
            << finalizedSimilarityUpdateReport.capacity_rejections
            << " finalized_similarity_ab_update_output="
            << options.finalized_similarity_ab_output
            << " finalized_similarity_ab_update_committed="
            << (finalizedSimilarityUpdateCommitted ? "yes" : "no");
    }
    std::size_t lifecycleActive = 0;
    std::size_t lifecycleUncertain = 0;
    std::size_t lifecycleObsolete = 0;
    std::size_t lifecycleReplaced = 0;
    // Report the state of the map that actually received lifecycle evidence.
    // In reference-first write-back mode that is the loaded fallback
    // descendant, while featureMap is intentionally kept immutable.
    for (const ORB_SLAM3::VisualFeature& feature :
         primaryUpdateMap->Features()) {
        switch (feature.lifecycle) {
            case ORB_SLAM3::VisualFeatureLifecycleState::ACTIVE:
                ++lifecycleActive;
                break;
            case ORB_SLAM3::VisualFeatureLifecycleState::UNCERTAIN:
                ++lifecycleUncertain;
                break;
            case ORB_SLAM3::VisualFeatureLifecycleState::OBSOLETE:
                ++lifecycleObsolete;
                break;
            case ORB_SLAM3::VisualFeatureLifecycleState::REPLACED:
                ++lifecycleReplaced;
                break;
        }
    }
    std::size_t lifecycleViewpointAbActive = 0;
    std::size_t lifecycleViewpointAbUncertain = 0;
    std::size_t lifecycleViewpointAbObsolete = 0;
    std::size_t lifecycleViewpointAbReplaced = 0;
    if (lifecycleViewpointAbMap) {
        for (const ORB_SLAM3::VisualFeature& feature :
             lifecycleViewpointAbMap->Features()) {
            switch (feature.lifecycle) {
                case ORB_SLAM3::VisualFeatureLifecycleState::ACTIVE:
                    ++lifecycleViewpointAbActive;
                    break;
                case ORB_SLAM3::VisualFeatureLifecycleState::UNCERTAIN:
                    ++lifecycleViewpointAbUncertain;
                    break;
                case ORB_SLAM3::VisualFeatureLifecycleState::OBSOLETE:
                    ++lifecycleViewpointAbObsolete;
                    break;
                case ORB_SLAM3::VisualFeatureLifecycleState::REPLACED:
                    ++lifecycleViewpointAbReplaced;
                    break;
            }
        }
    }
    std::cout << " lifecycle_input=" << lifecycleTotals.input_evidence
              << " lifecycle_visible=" << lifecycleTotals.visible_evidence
              << " lifecycle_matched=" << lifecycleTotals.matched_evidence
              << " lifecycle_ignored_unobserved="
              << lifecycleTotals.ignored_unobserved
              << " lifecycle_temporally_suppressed="
              << lifecycleTotals.temporally_suppressed
              << " lifecycle_viewpoint_checked="
              << lifecycleTotals.viewpoint_checked
              << " lifecycle_viewpoint_compatible="
              << lifecycleTotals.viewpoint_compatible
              << " lifecycle_viewpoint_suppressed="
              << lifecycleTotals.viewpoint_suppressed
              << " lifecycle_viewpoint_unknown="
              << lifecycleTotals.viewpoint_unknown
              << " lifecycle_invalid=" << lifecycleTotals.invalid_evidence
              << " lifecycle_uncertain=" << lifecycleTotals.became_uncertain
              << " lifecycle_obsolete=" << lifecycleTotals.became_obsolete
              << " lifecycle_reactivated=" << lifecycleTotals.reactivated
              << " lifecycle_newly_verified="
              << lifecycleTotals.newly_verified
              << " lifecycle_state_counts={active:" << lifecycleActive
              << ",uncertain:" << lifecycleUncertain
              << ",obsolete:" << lifecycleObsolete
              << ",replaced:" << lifecycleReplaced << "}";
    if (lifecycleViewpointAbMap) {
        std::cout << " lifecycle_viewpoint_ab_checked="
                  << lifecycleViewpointAbTotals.viewpoint_checked
                  << " lifecycle_viewpoint_ab_compatible="
                  << lifecycleViewpointAbTotals.viewpoint_compatible
                  << " lifecycle_viewpoint_ab_suppressed="
                  << lifecycleViewpointAbTotals.viewpoint_suppressed
                  << " lifecycle_viewpoint_ab_unknown="
                  << lifecycleViewpointAbTotals.viewpoint_unknown
                  << " lifecycle_viewpoint_ab_uncertain="
                  << lifecycleViewpointAbTotals.became_uncertain
                  << " lifecycle_viewpoint_ab_obsolete="
                  << lifecycleViewpointAbTotals.became_obsolete
                  << " lifecycle_viewpoint_ab_reactivated="
                  << lifecycleViewpointAbTotals.reactivated
                  << " lifecycle_viewpoint_ab_newly_verified="
                  << lifecycleViewpointAbTotals.newly_verified
                  << " lifecycle_viewpoint_ab_state_counts={active:"
                  << lifecycleViewpointAbActive
                  << ",uncertain:" << lifecycleViewpointAbUncertain
                  << ",obsolete:" << lifecycleViewpointAbObsolete
                  << ",replaced:" << lifecycleViewpointAbReplaced << "}";
    }
    std::cout << std::endl;
    if (queryUpdateEnabled) {
        std::cout << "[visual-localization] update_latency_ms="
                  << updateLatencyMs << std::endl;
    }
    if (lifecycleViewpointAbMap) {
        std::cout << "[visual-localization] "
                     "lifecycle_viewpoint_ab_update_latency_ms="
                  << lifecycleViewpointAbUpdateLatencyMs << std::endl;
    }
    if (alternateFeatureMap) {
        std::cout << "[visual-localization] ab_update_latency_ms="
                  << alternateUpdateLatencyMs << std::endl;
    }
    if (jointGateFeatureMap) {
        std::cout << "[visual-localization] joint_update_latency_ms="
                  << jointGateUpdateLatencyMs << std::endl;
    }
    if (finalizedSimilarityFeatureMap) {
        std::cout << "[visual-localization] "
                     "finalized_similarity_ab_update_latency_ms="
                  << finalizedSimilarityUpdateLatencyMs << std::endl;
    }
    for (const LocalizationAbArm& arm : localizationAbArms) {
        std::cout << "[visual-localization] localization_ab_result label="
                  << arm.spec.label << " solved=" << arm.solved_frames
                  << " accepted=" << arm.accepted_frames
                  << " features=" << arm.feature_map->Size()
                  << " indexed_prefix="
                  << (arm.keyframe_index_loaded
                          ? static_cast<long long>(
                                arm.keyframe_index->IndexedFeatureCount())
                          : -1LL)
                  << " selection_policy=none selected_map=null" << std::endl;
    }
    return WriteRuntimePhases() && processed > 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        ApplyConfiguredRandomSeed();
    } catch (const std::exception& error) {
        std::cerr << "[visual-localization] " << error.what() << std::endl;
        return 1;
    }
    if (argc < 2 || std::string(argv[1]) == "--help" ||
        std::string(argv[1]) == "-h") {
        PrintUsage();
        return argc < 2 ? 1 : 0;
    }

    const std::string mode = argv[1];
    CommandOptions options;
    std::string error;
    bool success = false;
    if (mode == "build" || mode == "build-gt") {
        if (argc < 6) {
            PrintUsage();
            return 1;
        }
        if (!ParseOptions(argc, argv, 6, &options, &error)) {
            std::cerr << "[visual-localization] " << error << std::endl;
            return 1;
        }
        success = RunBuild(
            argv[2], argv[3], argv[4], argv[5], options,
            mode == "build-gt");
    } else if (mode == "query") {
        if (argc < 7) {
            PrintUsage();
            return 1;
        }
        if (!ParseOptions(argc, argv, 7, &options, &error)) {
            std::cerr << "[visual-localization] " << error << std::endl;
            return 1;
        }
        if (options.deterministic_step) {
            cv::setNumThreads(1);
            Eigen::setNbThreads(1);
            std::cout << "[visual-localization] deterministic internal "
                         "threading: OpenCV=1 Eigen=1"
                      << std::endl;
        }
        success = RunQuery(argv[2], argv[3], argv[4], argv[5], argv[6], options);
    } else {
        std::cerr << "[visual-localization] unknown mode: " << mode << std::endl;
        PrintUsage();
        return 1;
    }
    return success ? 0 : 1;
}
