#ifndef RGBD_LOCAL_POSE_REFINER_H
#define RGBD_LOCAL_POSE_REFINER_H

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/StdVector>

#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ORB_SLAM3 {

using LocalPosePointVector = std::vector<
    Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>;
using LocalPoseMatrixVector = std::vector<
    Eigen::Matrix4f, Eigen::aligned_allocator<Eigen::Matrix4f>>;

struct RgbdLocalPoseRefinementConfig {
    bool enabled = true;
    int window_keyframes = 24;
    int window_step = 12;
    int minimum_matches = 100;
    int maximum_iterations = 15;
    float maximum_correspondence_m = 0.65f;
    float huber_m = 0.12f;
    float minimum_inlier_ratio = 0.15f;
    float maximum_correction_m = 0.80f;
    float maximum_rotation_deg = 4.0f;
    float minimum_improvement_m = 0.005f;
    float accepted_residual_m = 0.15f;
    float trim_quantile = 0.80f;
    float temporal_regularization = 0.25f;
    bool use_point_to_plane = true;
    int normal_neighbors = 12;
    float maximum_normal_curvature = 0.12f;
    float minimum_normal_match_ratio = 0.55f;
    float point_to_plane_damping = 1e-4f;
    int minimum_point_to_plane_rank = 3;
    float point_to_plane_min_eigen_ratio = 1e-5f;

    // Accepted local ICP windows become soft anchors in one trajectory-wide
    // least-squares deformation. First/second differences preserve local
    // odometry and prevent isolated rack matches from bending the dense map.
    bool trajectory_smoothing_enabled = true;
    float trajectory_velocity_regularization = 1.0f;
    float trajectory_acceleration_regularization = 3.0f;
    int trajectory_max_interpolation_gap_frames = 24;

    // Joint frame-to-model graph refinement. Every keyframe is a correction
    // node, reliable point-to-plane matches are unary anchors, and first/
    // second temporal differences preserve the relative SLAM motion.
    bool frame_pose_graph_enabled = true;
    int frame_pose_graph_iterations = 4;
    int frame_pose_graph_min_matches = 40;
    float frame_pose_graph_max_correspondence_m = 0.20f;
    float frame_pose_graph_huber_m = 0.05f;
    float frame_pose_graph_trim_quantile = 0.75f;
    float frame_pose_graph_identity_regularization = 0.08f;
    float frame_pose_graph_odometry_regularization = 0.80f;
    float frame_pose_graph_acceleration_regularization = 2.0f;
    float frame_pose_graph_rotation_smoothness_scale = 6.0f;
    // Symmetric point-to-plane edges between adjacent RGB-D keyframes add
    // measured relative geometry instead of merely assuming that the
    // incoming SLAM relative motion is exact.
    bool frame_pose_graph_pairwise_enabled = true;
    float frame_pose_graph_pairwise_regularization = 0.80f;
    int frame_pose_graph_pairwise_min_matches = 30;
    float frame_pose_graph_pairwise_max_correspondence_m = 0.18f;
    float frame_pose_graph_pairwise_huber_m = 0.04f;
    float frame_pose_graph_pairwise_trim_quantile = 0.70f;
    float frame_pose_graph_pairwise_max_median_residual_m = 0.06f;
    // Non-adjacent RGB-D edges close long-range route loops. Candidates are
    // selected from spatially nearby, temporally separated keyframes and
    // accepted only after strict symmetric geometry verification.
    bool frame_pose_graph_loop_enabled = true;
    float frame_pose_graph_loop_regularization = 1.20f;
    int frame_pose_graph_loop_min_temporal_separation = 18;
    int frame_pose_graph_loop_max_edges_per_frame = 2;
    float frame_pose_graph_loop_search_radius_m = 1.50f;
    int frame_pose_graph_loop_submap_radius_frames = 3;
    float frame_pose_graph_loop_submap_voxel_m = 0.08f;
    int frame_pose_graph_loop_submap_max_points = 4000;
    int frame_pose_graph_loop_min_matches = 150;
    float frame_pose_graph_loop_max_correspondence_m = 0.20f;
    float frame_pose_graph_loop_huber_m = 0.03f;
    float frame_pose_graph_loop_trim_quantile = 0.65f;
    float frame_pose_graph_loop_max_median_residual_m = 0.08f;
    float frame_pose_graph_loop_min_symmetric_overlap = 0.12f;
    // A larger correction envelope is allowed only when strict loop edges
    // and frozen-map anchors jointly constrain the route.
    float frame_pose_graph_loop_supported_rotation_p90_deg = 2.0f;
    float frame_pose_graph_loop_supported_displacement_p90_m = 0.28f;
    float frame_pose_graph_loop_min_supported_edge_ratio = 0.25f;
    // A long aisle can return to its starting area after the estimated path
    // has drifted beyond the ordinary loop search radius. Endpoint candidates
    // get a bounded path-derived seed, then must pass the same symmetric
    // RGB-D geometry checks as ordinary loop edges.
    bool frame_pose_graph_loop_endpoint_enabled = false;
    int frame_pose_graph_loop_endpoint_band_frames = 6;
    float frame_pose_graph_loop_endpoint_search_radius_m = 4.0f;
    float frame_pose_graph_loop_endpoint_max_yaw_deg = 20.0f;
    float frame_pose_graph_loop_endpoint_displacement_p90_m = 2.50f;
    float frame_pose_graph_loop_endpoint_rotation_p90_deg = 8.0f;
    float frame_pose_graph_max_step_m = 0.04f;
    float frame_pose_graph_max_step_deg = 0.35f;
    float frame_pose_graph_min_supported_frame_ratio = 0.25f;
    float frame_pose_graph_min_improvement_m = 0.0005f;
    float frame_pose_graph_min_improvement_ratio = 0.02f;
    float frame_pose_graph_max_displacement_p90_m = 0.18f;
    float frame_pose_graph_max_rotation_p90_deg = 1.0f;
    float frame_pose_graph_max_transition_p90_m = 0.04f;
    float frame_pose_graph_max_transition_p90_deg = 0.30f;

    // A frozen-map window can converge to the wrong copy of a repeated
    // structure. Commit the blended non-rigid correction only when the
    // complete route earns enough residual reduction without a large bend.
    bool route_guard_enabled = true;
    float route_min_improvement_m = 0.005f;
    float route_min_improvement_ratio = 0.15f;
    float route_min_accepted_window_ratio = 0.50f;
    float route_min_supported_frame_ratio = 0.30f;
    float route_max_displacement_p90_m = 0.25f;
    float route_max_rotation_p90_deg = 1.50f;

    // If a few aliased windows fail the route-level guard, retain only
    // contiguous, mutually consistent windows with clear local improvement.
    // Every accepted segment tapers to identity at both ends so it cannot
    // introduce a discontinuity into the camera trajectory.
    bool segmented_guard_enabled = true;
    int segment_min_windows = 2;
    int segment_taper_keyframes = 8;
    float segment_min_improvement_m = 0.006f;
    float segment_min_improvement_ratio = 0.12f;
    float segment_max_displacement_m = 0.18f;
    float segment_max_rotation_deg = 1.10f;
    float segment_max_transition_m = 0.08f;
    float segment_max_transition_deg = 0.60f;

    // With no frozen belief map, refine disjoint adjacent depth submaps in
    // both temporal directions. Fixing both route ends preserves the gauge of
    // ORB-SLAM's closed trajectory and prevents chained-ICP drift.
    bool bootstrap_enabled = true;
    int bootstrap_block_keyframes = 12;
    int bootstrap_history_blocks = 3;
    int bootstrap_max_points_per_block = 12000;
    float bootstrap_voxel_m = 0.12f;
    float bootstrap_max_correspondence_m = 0.30f;
    float bootstrap_max_transition_m = 0.18f;
    float bootstrap_max_transition_deg = 1.50f;
    float bootstrap_max_edge_disagreement_m = 0.08f;
    float bootstrap_max_edge_disagreement_deg = 0.60f;
    float bootstrap_min_route_improvement_m = 0.005f;
    float bootstrap_min_route_improvement_ratio = 0.15f;
    float bootstrap_min_consensus_edge_ratio = 0.55f;
    float bootstrap_max_route_displacement_p90_m = 0.25f;
    float bootstrap_max_route_rotation_p90_deg = 1.50f;
    float bootstrap_identity_regularization = 0.25f;
};

struct RgbdLocalPoseWindowReport {
    int source_points = 0;
    int matches = 0;
    float inlier_ratio = 0.0f;
    float median_before_m = 0.0f;
    float median_after_m = 0.0f;
    float correction_displacement_m = 0.0f;
    float correction_rotation_deg = 0.0f;
    bool accepted = false;
};

struct RgbdLocalPoseWindow {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    int center = 0;
    int begin = 0;
    int end = 0;
    Eigen::Vector3f pivot = Eigen::Vector3f::Zero();
    Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
    RgbdLocalPoseWindowReport report;
};

using RgbdLocalPoseWindowVector = std::vector<
    RgbdLocalPoseWindow,
    Eigen::aligned_allocator<RgbdLocalPoseWindow>>;

struct RgbdBootstrapPoseReport {
    int blocks_total = 0;
    int forward_blocks_accepted = 0;
    int backward_blocks_accepted = 0;
    int bidirectional_edges_accepted = 0;
    int bidirectional_edges_rejected = 0;
    int consensus_blocks = 0;
    int frames_corrected = 0;
    bool route_accepted = false;
    float median_before_m = 0.0f;
    float median_after_m = 0.0f;
    float residual_improvement_ratio = 0.0f;
    float consensus_edge_ratio = 0.0f;
    float correction_p90_m = 0.0f;
    float rotation_p90_deg = 0.0f;
};

struct RgbdLocalPoseRouteReport {
    int windows_total = 0;
    int windows_accepted = 0;
    int frames_supported = 0;
    bool route_accepted = false;
    bool segmented_fallback_accepted = false;
    int segments_accepted = 0;
    int segment_windows_accepted = 0;
    int segment_frames_supported = 0;
    float median_before_m = 0.0f;
    float median_after_m = 0.0f;
    float residual_improvement_ratio = 0.0f;
    float accepted_window_ratio = 0.0f;
    float supported_frame_ratio = 0.0f;
    float correction_p90_m = 0.0f;
    float rotation_p90_deg = 0.0f;
};

struct RgbdFramePoseGraphReport {
    bool attempted = false;
    bool accepted = false;
    bool self_consistency_only = false;
    bool loop_envelope_relaxed = false;
    int frames_total = 0;
    int frames_anchored = 0;
    int frames_relative_supported = 0;
    int frames_corrected = 0;
    int anchor_matches = 0;
    int pair_edges_total = 0;
    int pair_edges_supported = 0;
    int pair_matches = 0;
    int loop_edges_candidates = 0;
    int loop_edges_supported = 0;
    int loop_matches = 0;
    int loop_rejected_matches = 0;
    int loop_rejected_overlap = 0;
    int loop_rejected_residual = 0;
    int loop_rejected_rank = 0;
    int iterations = 0;
    float supported_frame_ratio = 0.0f;
    float pair_supported_edge_ratio = 0.0f;
    float loop_supported_edge_ratio = 0.0f;
    float median_before_m = 0.0f;
    float median_after_m = 0.0f;
    float pair_median_before_m = 0.0f;
    float pair_median_after_m = 0.0f;
    float loop_median_before_m = 0.0f;
    float loop_median_after_m = 0.0f;
    float residual_improvement_ratio = 0.0f;
    float correction_p90_m = 0.0f;
    float rotation_p90_deg = 0.0f;
    float transition_p90_m = 0.0f;
    float transition_p90_deg = 0.0f;
};

// Robust local SE(3) registration used before dense RGB-D integration. The
// caller forms overlapping temporal windows; this class aligns each window to
// a frozen prior cloud and blends accepted corrections along the trajectory.
class RgbdLocalPoseRefiner {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    RgbdLocalPoseRefiner(
        const LocalPosePointVector& target,
        const RgbdLocalPoseRefinementConfig& config);

    bool IsReady() const;
    size_t TargetSize() const;

    RgbdLocalPoseWindow RefineWindow(
        const LocalPosePointVector& source,
        int center,
        int begin,
        int end,
        const Eigen::Matrix4f& initial = Eigen::Matrix4f::Identity()) const;

    LocalPoseMatrixVector BlendCorrections(
        const LocalPosePointVector& frame_pivots,
        const RgbdLocalPoseWindowVector& windows,
        std::vector<int>* support_windows = nullptr) const;

    LocalPoseMatrixVector GuardRouteCorrections(
        const LocalPosePointVector& frame_pivots,
        const RgbdLocalPoseWindowVector& windows,
        const LocalPoseMatrixVector& proposed_corrections,
        std::vector<int>* support_windows,
        RgbdLocalPoseRouteReport* report = nullptr) const;

    LocalPoseMatrixVector RefineFramePoseGraph(
        const std::vector<LocalPosePointVector>& frame_points,
        const LocalPosePointVector& frame_pivots,
        const LocalPoseMatrixVector& initial_corrections,
        const std::vector<int>& initial_support,
        std::vector<int>* support_frames = nullptr,
        RgbdFramePoseGraphReport* report = nullptr) const;

    // Public for deterministic synthetic regression tests.
    static Eigen::Matrix4f EstimateWeightedRigid(
        const LocalPosePointVector& source,
        const LocalPosePointVector& target,
        const std::vector<float>& weights);

private:
    bool TargetNormal(int targetIndex, Eigen::Vector3f& normal) const;
    bool EstimatePointToPlaneIncrement(
        const LocalPosePointVector& source,
        const std::vector<int>& targetIndices,
        const std::vector<float>& distances,
        const Eigen::Vector3f& pivot,
        Eigen::Matrix4f& increment) const;

    RgbdLocalPoseRefinementConfig mConfig;
    pcl::PointCloud<pcl::PointXYZ>::Ptr mTarget;
    pcl::KdTreeFLANN<pcl::PointXYZ> mTree;
    mutable LocalPosePointVector mTargetNormals;
    mutable std::vector<uint8_t> mTargetNormalState;
};

// Self-consistency refinement for the first RGB-D route, where no prior map
// is available. Samples and pivots are already in the frozen ORB-SLAM map
// coordinates. Returned matrices are per-frame left-multiplied corrections.
class RgbdBootstrapPoseRefiner {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    static LocalPoseMatrixVector Refine(
        const std::vector<LocalPosePointVector>& frame_points,
        const LocalPosePointVector& frame_pivots,
        const RgbdLocalPoseRefinementConfig& config,
        std::vector<int>* support_windows = nullptr,
        RgbdBootstrapPoseReport* report = nullptr);
};

} // namespace ORB_SLAM3

#endif // RGBD_LOCAL_POSE_REFINER_H
