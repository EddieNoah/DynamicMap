#ifndef RGBD_DENSE_MAPPER_H
#define RGBD_DENSE_MAPPER_H

#include "ObservationDelta.h"

#include <Eigen/Dense>
#include <Eigen/StdVector>

#include <cstddef>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class Map;
class KeyFrame;
class BeliefMap;

struct RgbdKeyframeCorrection {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    const KeyFrame* keyframe = nullptr;
    // Left-multiplied SE(3) correction in the global map frame.
    Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
    int support_windows = 0;
};

using RgbdKeyframeCorrectionVector = std::vector<
    RgbdKeyframeCorrection,
    Eigen::aligned_allocator<RgbdKeyframeCorrection>>;

using RgbdPoseMatrixVector = std::vector<
    Eigen::Matrix4f, Eigen::aligned_allocator<Eigen::Matrix4f>>;

// Optional motion prior for a wheeled RGB-D-inertial platform operating on a
// level floor. It is applied only to dense back-projection poses; the sparse
// ORB-SLAM trajectory and map remain untouched.
struct RgbdPlanarPoseConfig {
    bool enabled = false;
    bool stabilize_tilt = true;
    int minimum_keyframes = 10;
    // Recovery keyframes are useful for tracking continuity, but their poses
    // are not trusted enough to define dense route geometry by default.
    bool include_recovery_keyframes = false;
    float maximum_height_correction_m = 1.5f;
    float maximum_tilt_correction_deg = 4.0f;
};

struct RgbdPlanarPoseReport {
    bool applied = false;
    int keyframes_total = 0;
    int keyframes_corrected = 0;
    float reference_height_m = 0.0f;
    float height_span_before_m = 0.0f;
    float height_span_after_m = 0.0f;
    float tilt_p90_before_deg = 0.0f;
    float tilt_p90_after_deg = 0.0f;
    float maximum_height_correction_m = 0.0f;
    float maximum_tilt_correction_deg = 0.0f;
};

using RgbdDensePointVector = std::vector<
    Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>;

struct RgbdSurfaceFrame {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    KeyFrame* keyframe = nullptr;
    Eigen::Matrix4f T_camera_to_global = Eigen::Matrix4f::Identity();
    Eigen::Vector3f camera_position = Eigen::Vector3f::Zero();
    RgbdDensePointVector points;
    // Parallel to points. A value below one records reduced confidence for a
    // grazing depth observation and is retained by prior-route re-fusion.
    std::vector<float> weights;
};

using RgbdSurfaceFrameVector = std::vector<
    RgbdSurfaceFrame, Eigen::aligned_allocator<RgbdSurfaceFrame>>;

struct RgbdDenseConfig {
    float voxel_size = 0.05f;
    // ORB-SLAM3 convention: metric_depth = raw_depth / depth_map_factor.
    float depth_map_factor = 1000.0f;
    float min_depth_m = 0.15f;
    float max_depth_m = 12.0f;
    int surface_pixel_step = 3;
    int free_pixel_step = 18;
    int max_surface_samples_per_keyframe = 60000;
    float edge_absolute_m = 0.08f;
    float edge_relative = 0.025f;
    // Do not mark the surface itself (or the immediately adjacent voxel) free.
    float free_surface_margin_m = 0.0f;
    // Depth at a grazing viewing angle is systematically less reliable on
    // shelf side panels. Estimate a local depth normal, reject extreme rays,
    // and reduce the occupied evidence weight until the surface is viewed
    // sufficiently front-on.
    bool incidence_weighting = true;
    float minimum_incidence_cosine = 0.12f;
    float full_weight_incidence_cosine = 0.55f;
    float minimum_incidence_weight = 0.15f;
    // Keep auxiliary RGB-D recovery keyframes out of dense geometry unless
    // explicitly requested. They remain available to the tracker.
    bool include_recovery_keyframes = false;
    // Image dimensions used internally by ORB-SLAM3 after optional resize.
    // The depth source may retain its original dimensions, so its intrinsics
    // must be scaled from this tracking resolution before back-projection.
    int tracking_image_width = 0;
    int tracking_image_height = 0;
    // Optional real image timestamps. In inertial mode keyframe timestamps
    // are not index/fps, so depth frames must be located on this time axis.
    std::vector<double> source_frame_timestamps;
    bool generate_free_space = true;

    // Direct visibility test for committed old voxels.  For each voxel, nearby
    // current keyframes are checked in depth image space.  A measured surface
    // clearly behind the projected voxel is reliable deletion evidence;
    // agreement is retained as a veto against carving pose-noise boundaries.
    bool enable_prior_depth_probe = true;
    int prior_probe_nearest_views = 16;
    int prior_probe_max_valid_views = 8;
    int prior_probe_patch_radius_px = 1;
    float prior_probe_free_margin_m = 0.10f;
    float prior_probe_relative_margin = 0.02f;
};

class RgbdDenseMapper {
public:
    struct Report {
        size_t keyframes_total = 0;
        size_t keyframes_used = 0;
        size_t recovery_keyframes_skipped = 0;
        size_t keyframes_missing_depth = 0;
        size_t depth_samples_valid = 0;
        size_t depth_samples_rejected_edge = 0;
        size_t depth_samples_rejected_incidence = 0;
        size_t occupied_voxels = 0;
        size_t free_voxels = 0;
        size_t prior_voxels_tested = 0;
        size_t prior_voxels_visible = 0;
        size_t prior_voxels_free = 0;
        size_t prior_voxels_confirmed = 0;
        size_t prior_voxels_ambiguous = 0;
    };

    struct Result {
        std::vector<ObservationDelta::Hit> hits;
        std::vector<ObservationDelta::FreeSpace> free_space;
        Report report;
    };

    explicit RgbdDenseMapper(RgbdDenseConfig config);

    Result Build(Map* map,
                 const std::string& depthSource,
                 double sourceFps,
                 const Eigen::Matrix4f& T_client_to_global =
                     Eigen::Matrix4f::Identity(),
                 const RgbdKeyframeCorrectionVector* poseCorrections =
                     nullptr,
                 const BeliefMap* priorMap = nullptr) const;

    // Samples depth surfaces per keyframe in global coordinates. This is a
    // lightweight input for temporal-window pose refinement and deliberately
    // does not generate occupied/free-space evidence.
    RgbdSurfaceFrameVector SampleSurfaceFrames(
        Map* map,
        const std::string& depthSource,
        double sourceFps,
        const Eigen::Matrix4f& T_client_to_global,
        int pixelStep,
        int maxSamplesPerKeyframe,
        const RgbdKeyframeCorrectionVector* poseCorrections = nullptr) const;

    // Replaces sparse occupied evidence with depth surfaces while preserving
    // an ORB descriptor when the sparse and dense observations share a voxel.
    static void MergeIntoDelta(const Result& dense, ObservationDelta& delta);

    static Eigen::Vector3f BackProjectPixel(int x, int y, float depth,
                                            float fx, float fy,
                                            float cx, float cy);
    // Returns a weight in (0, 1] or -1 when the observation is too grazing.
    static float ComputeIncidenceWeight(
        const Eigen::Vector3f& center,
        const Eigen::Vector3f& left,
        const Eigen::Vector3f& right,
        const Eigen::Vector3f& up,
        const Eigen::Vector3f& down,
        float minimumCosine,
        float fullWeightCosine,
        float minimumWeight);
    static std::vector<VoxelKey> TraceFreeVoxels(
        const Eigen::Vector3f& origin,
        const Eigen::Vector3f& surface,
        float voxelSize,
        float surfaceMargin);
    static Eigen::Matrix4f ApplyPoseCorrection(
        const Eigen::Matrix4f& T_camera_to_global,
        const Eigen::Matrix4f& correction);

    // Estimate one left-multiplied correction per camera pose. The global Z
    // axis is treated as gravity: camera centers are brought to a robust
    // common height and, optionally, camera tilt is brought to a robust
    // route-wide mounting direction while yaw remains free.
    static RgbdPoseMatrixVector EstimatePlanarPoseCorrections(
        const RgbdPoseMatrixVector& cameraToGlobal,
        const RgbdPlanarPoseConfig& config,
        RgbdPlanarPoseReport* report = nullptr);

    static RgbdKeyframeCorrectionVector BuildPlanarPoseCorrections(
        Map* map,
        const Eigen::Matrix4f& T_client_to_global,
        const RgbdPlanarPoseConfig& config,
        RgbdPlanarPoseReport* report = nullptr);

private:
    RgbdDenseConfig mConfig;
};

} // namespace ORB_SLAM3

#endif // RGBD_DENSE_MAPPER_H
