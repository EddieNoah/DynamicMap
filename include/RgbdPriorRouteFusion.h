#ifndef RGBD_PRIOR_ROUTE_FUSION_H
#define RGBD_PRIOR_ROUTE_FUSION_H

#include "RgbdDenseMapper.h"
#include "RgbdLocalPoseRefiner.h"

#include <Eigen/StdVector>

#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

namespace ORB_SLAM3 {

class KeyFrame;

// Persistent dense observations used only while constructing the unchanged
// prior map. Keeping per-keyframe points allows a later, oppositely travelled
// route to correct local shape errors in both routes before the prior is
// voxelized again.
struct RgbdPriorFrame {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    // Transient links used to export the effective dense trajectory for the
    // route currently being processed. They are not serialized because
    // KeyFrame pointers are valid only during the current process.
    const KeyFrame* keyframe = nullptr;
    Eigen::Matrix4f source_correction = Eigen::Matrix4f::Identity();
    Eigen::Vector3f camera_position = Eigen::Vector3f::Zero();
    RgbdDensePointVector points;
    std::vector<float> weights;
};

using RgbdPriorFrameVector = std::vector<
    RgbdPriorFrame, Eigen::aligned_allocator<RgbdPriorFrame>>;

struct RgbdPriorRoute {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    std::string route_id;
    RgbdPriorFrameVector frames;
};

using RgbdPriorRouteVector = std::vector<
    RgbdPriorRoute, Eigen::aligned_allocator<RgbdPriorRoute>>;

// Optional warehouse prior. Low-curvature vertical surface normals provide a
// Manhattan heading in each dense keyframe. Slowly varying yaw drift is
// removed by rotating that frame's dense observations about its camera
// centre; the sparse SLAM trajectory remains unchanged.
struct RgbdManhattanYawConfig {
    bool enabled = false;
    int minimum_frames = 20;
    int minimum_normals_per_frame = 40;
    int normal_neighbors = 12;
    int maximum_points_per_frame = 1400;
    float normal_voxel_m = 0.10f;
    float maximum_normal_curvature = 0.06f;
    float maximum_vertical_normal_z = 0.35f;
    float minimum_frame_strength = 0.20f;
    int temporal_radius_frames = 4;
    float maximum_yaw_correction_deg = 8.0f;
    float maximum_yaw_transition_deg = 0.75f;
    float correction_fraction = 1.0f;
};

struct RgbdManhattanYawReport {
    bool applied = false;
    int routes = 0;
    int frames_total = 0;
    int frames_with_evidence = 0;
    int frames_corrected = 0;
    int vertical_normals = 0;
    float reference_axis_deg = 0.0f;
    float yaw_p90_before_deg = 0.0f;
    float yaw_p90_after_deg = 0.0f;
    float maximum_yaw_correction_deg = 0.0f;
};

// Straight warehouse traversals should keep long rack faces at an
// approximately constant lateral coordinate. This optional pass detects long
// path segments parallel to either Manhattan axis, extracts supporting
// vertical surfaces and removes only the drift confirmed by those surfaces.
// Camera observations and their camera centre receive the same bounded
// translation, so local RGB-D geometry and along-track scale are preserved.
struct RgbdManhattanLateralConfig {
    bool enabled = false;
    int minimum_frames = 12;
    float minimum_segment_length_m = 2.0f;
    int tangent_radius_frames = 5;
    float maximum_heading_residual_deg = 20.0f;
    int endpoint_taper_frames = 4;
    float maximum_lateral_correction_m = 0.40f;
    float maximum_lateral_transition_m = 0.05f;
    float correction_fraction = 0.75f;
    int minimum_surface_frames = 8;
    float maximum_surface_distance_m = 6.0f;
    float minimum_surface_residual_m = 0.06f;
    float minimum_surface_improvement_ratio = 0.10f;
    // A correction that improves the aggregate residual must not make an
    // individually supported rack face noticeably less parallel to the
    // Manhattan axis.
    float maximum_surface_tilt_increase_deg = 0.25f;
    // A follow-up pass can remove only the linear rack-face slope relative
    // to the shared Manhattan axis. This avoids warping locally irregular
    // but globally straight shelves merely to reduce point scatter.
    bool linear_surface_tilt_only = false;
    // The linear tilt pass is deliberately opt-in: a wrong route pose can
    // otherwise turn a small residual into a visibly warped rack face.
    bool surface_tilt_pass_enabled = false;
    float maximum_surface_tilt_correction_m = 0.20f;
    float surface_tilt_correction_fraction = 1.0f;
    float minimum_surface_tilt_deg = 1.0f;
    float minimum_surface_tilt_length_m = 4.0f;
    int minimum_surface_tilt_frames = 30;
    float minimum_surface_tilt_improvement_deg = 0.10f;
    float maximum_surface_scatter_increase_m = 0.02f;
};

struct RgbdManhattanLateralSegmentReport {
    std::string route_id;
    int begin_frame = 0;
    int end_frame = 0;
    int surface_frames = 0;
    bool accepted = false;
    std::string decision;
    float path_p90_before_m = 0.0f;
    float path_p90_after_m = 0.0f;
    float surface_p90_before_m = 0.0f;
    float surface_p90_after_m = 0.0f;
    float surface_tilt_before_deg = 0.0f;
    float surface_tilt_after_deg = 0.0f;
    float maximum_surface_tilt_increase_deg = 0.0f;
    float maximum_candidate_correction_m = 0.0f;
};

struct RgbdManhattanLateralReport {
    bool applied = false;
    int routes = 0;
    int frames_total = 0;
    int segments_detected = 0;
    int segments_corrected = 0;
    int segments_surface_supported = 0;
    int segments_rejected = 0;
    int segments_tilt_guarded = 0;
    int frames_corrected = 0;
    int surface_frames = 0;
    float reference_axis_deg = 0.0f;
    float lateral_p90_before_m = 0.0f;
    float lateral_p90_after_m = 0.0f;
    float surface_p90_before_m = 0.0f;
    float surface_p90_after_m = 0.0f;
    float surface_tilt_p90_before_deg = 0.0f;
    float surface_tilt_p90_after_deg = 0.0f;
    float maximum_lateral_correction_m = 0.0f;
    float maximum_route_gauge_shift_m = 0.0f;
    std::vector<RgbdManhattanLateralSegmentReport> segment_reports;
};

// Long warehouse rack faces provide a stronger route-scale constraint than
// frame-to-frame overlap alone.  This pass uses only vertical planar samples
// that persist across a straight traversal, estimates a small SE(2) correction
// for each supported frame, and retains only the low-order drift component.
// The route's mean translation and yaw remain unchanged.
struct RgbdRackPlaneConfig {
    bool enabled = false;
    int minimum_frames = 24;
    float minimum_segment_length_m = 5.0f;
    int tangent_radius_frames = 5;
    float maximum_heading_residual_deg = 20.0f;
    int endpoint_taper_frames = 8;
    int minimum_surface_frames = 18;
    int minimum_samples_per_frame = 20;
    int maximum_points_per_frame = 1800;
    float maximum_surface_distance_m = 6.0f;
    float surface_band_m = 0.30f;
    float minimum_surface_span_m = 4.0f;
    float maximum_lateral_correction_m = 0.50f;
    float maximum_yaw_correction_deg = 2.0f;
    float maximum_lateral_transition_m = 0.05f;
    float maximum_yaw_transition_deg = 0.25f;
    float correction_fraction = 0.75f;
    float minimum_residual_m = 0.06f;
    float minimum_improvement_ratio = 0.10f;
    float minimum_tilt_deg = 0.75f;
    float minimum_tilt_improvement_deg = 0.15f;
    float maximum_scatter_increase_m = 0.02f;
};

struct RgbdRackPlaneSegmentReport {
    std::string route_id;
    int begin_frame = 0;
    int end_frame = 0;
    int surface_frames = 0;
    int surface_samples = 0;
    bool accepted = false;
    std::string decision;
    float residual_p90_before_m = 0.0f;
    float residual_p90_after_m = 0.0f;
    float tilt_before_deg = 0.0f;
    float tilt_after_deg = 0.0f;
    float maximum_lateral_correction_m = 0.0f;
    float maximum_yaw_correction_deg = 0.0f;
};

struct RgbdRackPlaneReport {
    bool applied = false;
    int routes = 0;
    int frames_total = 0;
    int segments_detected = 0;
    int segments_corrected = 0;
    int segments_rejected = 0;
    int frames_corrected = 0;
    int surface_frames = 0;
    int surface_samples = 0;
    float reference_axis_deg = 0.0f;
    float residual_p90_before_m = 0.0f;
    float residual_p90_after_m = 0.0f;
    float tilt_p90_before_deg = 0.0f;
    float tilt_p90_after_deg = 0.0f;
    float maximum_lateral_correction_m = 0.0f;
    float maximum_yaw_correction_deg = 0.0f;
    float maximum_route_gauge_shift_m = 0.0f;
    std::vector<RgbdRackPlaneSegmentReport> segment_reports;
};

struct RgbdPriorFusionConfig {
    bool enabled = true;
    int optimization_iterations = 2;
    float correction_fraction = 0.35f;
    float optimization_voxel_m = 0.12f;
    int max_points_per_frame = 6000;
    int max_points_per_window = 18000;
    int max_target_points = 400000;
};

struct RgbdPriorFusionReport {
    int routes = 0;
    int iterations_run = 0;
    int route_updates_accepted = 0;
    int segmented_updates_accepted = 0;
    int frames_corrected = 0;
    int windows_accepted = 0;
    float maximum_applied_translation_m = 0.0f;
    float maximum_applied_rotation_deg = 0.0f;
    size_t rebuilt_voxels = 0;
};

struct RgbdCameraPathOverlapReport {
    bool valid = false;
    int source_positions = 0;
    int reference_positions = 0;
    // The raw reverse score uses every archived reference position as its
    // denominator.  This is useful as a global coverage diagnostic, but it
    // is not a suitable gate when the current route scans only a sub-area.
    float forward_overlap = 0.0f;
    float reverse_overlap = 0.0f;
    // Reverse coverage restricted to reference positions inside the local
    // corridor of the transformed source path.  This is the symmetric score
    // used by the route gate.
    int local_reference_positions = 0;
    float local_reverse_overlap = 0.0f;
    float local_reference_radius_m = 0.0f;
    float symmetric_overlap = 0.0f;
    float forward_median_m = 0.0f;
    float reverse_median_m = 0.0f;
};

class RgbdPriorRouteFusion {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    static std::string ArchivePath(const std::string& beliefRepoDirectory);

    static RgbdPriorRoute BuildRoute(
        const std::string& routeId,
        const RgbdSurfaceFrameVector& frames,
        const RgbdKeyframeCorrectionVector& corrections);

    static void AddOrReplace(RgbdPriorRoute route,
                             RgbdPriorRouteVector& routes);

    // Scores a transformed camera path against archived routes in the XY
    // plane. This is used only while fusing repeated observations of an
    // unchanged prior; it disambiguates geometrically similar parallel aisles.
    static RgbdCameraPathOverlapReport EvaluateCameraPathOverlap(
        const RgbdDensePointVector& sourceCameraPositions,
        const RgbdPriorRouteVector& referenceRoutes,
        const Eigen::Matrix4f& sourceToReference,
        float maximumDistanceM,
        float localReferenceRadiusM = 0.0f);

    static bool Save(const std::string& archivePath,
                     const RgbdPriorRouteVector& routes);
    static bool Load(const std::string& archivePath,
                     RgbdPriorRouteVector& routes);

    // Every route is registered to the union of the other routes from the
    // same iteration. Guarded corrections are damped and then applied
    // simultaneously, so the first route is not treated as immutable truth.
    static RgbdPriorFusionReport Optimize(
        RgbdPriorRouteVector& routes,
        const RgbdLocalPoseRefinementConfig& localPoseConfig,
        const RgbdPriorFusionConfig& fusionConfig);

    // Enforces only a shared horizontal Manhattan direction. Translation,
    // camera height and the global coordinate gauge are not changed.
    static RgbdManhattanYawReport RegularizeManhattanYaw(
        RgbdPriorRouteVector& routes,
        const RgbdManhattanYawConfig& config);

    // Removes route-local lateral drift on long straight Manhattan segments.
    // A segment is accepted only when vertical rack-face residuals improve;
    // each accepted segment preserves its mean lateral coordinate, and no
    // correction is applied along the segment's travel direction.
    static RgbdManhattanLateralReport RegularizeManhattanLateralDrift(
        RgbdPriorRouteVector& routes,
        const RgbdManhattanYawConfig& evidenceConfig,
        const RgbdManhattanLateralConfig& config);

    // Jointly corrects route-local yaw and lateral drift from persistent rack
    // planes.  A robust linear drift curve is fitted per straight segment;
    // residual, tilt, temporal-transition and gauge guards must all pass before
    // the corresponding dense observations are changed.
    static RgbdRackPlaneReport RegularizeManhattanRackPlanes(
        RgbdPriorRouteVector& routes,
        const RgbdManhattanYawConfig& evidenceConfig,
        const RgbdRackPlaneConfig& config);

    // Builds one authoritative prior voxel per occupied key. Each route first
    // contributes a local centroid, preventing a route with more keyframes
    // from dominating another route.
    static std::vector<std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>>
    BuildSeedVoxels(const RgbdPriorRouteVector& routes, float voxelSize);
};

} // namespace ORB_SLAM3

#endif // RGBD_PRIOR_ROUTE_FUSION_H
