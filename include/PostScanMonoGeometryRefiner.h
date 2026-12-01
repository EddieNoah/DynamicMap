#ifndef ORB_SLAM3_POST_SCAN_MONO_GEOMETRY_REFINER_H
#define ORB_SLAM3_POST_SCAN_MONO_GEOMETRY_REFINER_H

#include "PostScanLocalMapSnapshot.h"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// Scan-end-only RGB/IMU geometry conditioning.  The refiner operates on a
// value copy of the captured observations.  It never changes Tracker, Atlas,
// KeyFrames, or the persistent map.
class PostScanMonoGeometryRefiner {
public:
    struct Config {
        bool enabled = true;
        int maximum_iterations = 6;
        int point_iterations = 2;
        int minimum_pose_observations = 8;
        float maximum_normalized_reprojection_error = 3.0f;
        float huber_pixel_error = 2.0f;
        float pose_prior_weight = 0.02f;
        // The incoming local poses already include the active IMU solution.
        // This regularizer keeps the temporary correction close to that
        // metric visual-inertial motion and prevents a free monocular warp.
        float imu_motion_regularization = 0.8f;
        float anchor_weight = 4.0f;
        float maximum_pose_translation_correction_m = 0.25f;
        float maximum_pose_rotation_correction_deg = 3.0f;
        float minimum_cost_improvement_ratio = 1.0e-3f;
        float minimum_anchor_inlier_distance_m = 0.50f;
        std::size_t maximum_anchor_count = 512;
    };

    struct Anchor {
        uint64_t local_track_id = kInvalidVisualTrackId;
        Eigen::Vector3f target_position = Eigen::Vector3f::Zero();
    };
    using AnchorVector = std::vector<Anchor,
        Eigen::aligned_allocator<Anchor>>;

    struct Report {
        struct PoseOverride {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            uint64_t keyframe_id = 0;
            double timestamp = 0.0;
            Eigen::Matrix4f initial_camera_from_local =
                Eigen::Matrix4f::Identity();
            Eigen::Matrix4f camera_from_local = Eigen::Matrix4f::Identity();
        };
        using PoseOverrideVector = std::vector<PoseOverride,
            Eigen::aligned_allocator<PoseOverride>>;

        bool attempted = false;
        bool accepted = false;
        bool rolled_back = false;
        std::size_t input_landmarks = 0;
        std::size_t input_observations = 0;
        std::size_t pose_nodes = 0;
        std::size_t anchor_candidates = 0;
        std::size_t anchor_inliers = 0;
        int iterations = 0;
        int pose_updates = 0;
        int point_updates = 0;
        std::size_t supported_observations = 0;
        float initial_cost = -1.0f;
        float final_cost = -1.0f;
        float reprojection_p95_before_px = -1.0f;
        float reprojection_p95_after_px = -1.0f;
        float maximum_pose_translation_correction_m = 0.0f;
        float maximum_pose_rotation_correction_deg = 0.0f;
        bool coarse_transform_applied = false;
        Eigen::Matrix4f coarse_map_from_local = Eigen::Matrix4f::Identity();
        PoseOverrideVector pose_overrides;
        std::string rejection_reason;
    };

    static bool Refine(
        PostScanLocalMapSnapshot::LandmarkVector* landmarks,
        const AnchorVector& anchors,
        const Config& config,
        Report* report = nullptr,
        std::string* error = nullptr);
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_POST_SCAN_MONO_GEOMETRY_REFINER_H
