#ifndef ORB_SLAM3_SESSION_SUBMAP_H
#define ORB_SLAM3_SESSION_SUBMAP_H

#include "VisualFeatureMap.h"

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ORB_SLAM3 {

// A fallback observation stays in the VIO/SLAM local frame until the bridge
// segment has passed all quality checks.  This prevents an early bridge
// estimate from being baked irreversibly into persistent-map coordinates.
struct LocalVisualFeatureObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3f local_position = Eigen::Vector3f::Zero();
    Eigen::Vector3f local_camera_center = Eigen::Vector3f::Zero();
    Eigen::Vector2f pixel = Eigen::Vector2f::Zero();
    Eigen::Matrix3f local_from_camera_rotation = Eigen::Matrix3f::Identity();
    Eigen::Vector3f fixed_map_camera_center = Eigen::Vector3f::Zero();
    Eigen::Matrix3f fixed_map_from_camera_rotation =
        Eigen::Matrix3f::Identity();
    cv::Mat descriptor;  // 1 x 32, CV_8U
    double timestamp = 0.0;
    int frame_index = -1;
    uint32_t source_id = 0;
    uint8_t observation_origin = static_cast<uint8_t>(
        VisualObservationOrigin::STABLE_BRIDGE);
    uint64_t track_id = kInvalidVisualTrackId;
    int anchor_age_frames = -1;
    uint32_t triangulation_observations = 0;
    float local_position_uncertainty_m = -1.0f;
    bool has_camera_center = false;
    bool has_projection_geometry = false;
    bool has_fixed_map_camera_pose = false;
    VisualObservationGeometrySource geometry_source =
        VisualObservationGeometrySource::UNKNOWN;
};

using LocalVisualFeatureObservationVector = std::vector<
    LocalVisualFeatureObservation,
    Eigen::aligned_allocator<LocalVisualFeatureObservation>>;

struct SessionSubmapConfig {
    std::size_t maximum_observations = 500000;
    int minimum_segment_observation_frames = 3;
    int maximum_segment_frames = 120;

    // Split a segment if the stable bridge moves farther than these limits.
    // The previous segment keeps its last accepted transform and the new
    // observations remain independently correctable.
    float maximum_bridge_drift_m = 0.25f;
    float maximum_bridge_drift_deg = 5.0f;
    float maximum_bridge_scale_drift = 0.05f;

    // A segment whose bridge uncertainty exceeds either limit is isolated
    // from the persistent map at drain time.
    float maximum_bridge_translation_rmse_m = 0.20f;
    float maximum_bridge_rotation_rmse_deg = 5.0f;

    // Accepted bridge estimates form local correction control points.  At
    // drain time, observations between nearby controls use an interpolated
    // transform instead of one SE(3) for the complete segment.  This is a
    // bounded local refinement for VIO drift/deformation, not a replacement
    // for the global bridge quality gate.
    // Accepted anchors are refined by default so every session submap uses
    // the same bounded, posterior local-to-map correction policy.  Clients
    // that need the legacy single-transform behavior can disable it
    // explicitly.
    bool local_anchor_refinement = true;
    // Optional chain pose-graph refinement for the accepted bridge controls.
    // Unary terms retain measured anchors, adjacent-node terms suppress
    // jitter, and Huber weights reduce the influence of isolated anchors.
    // The final correction is bounded relative to the segment transform.
    bool local_anchor_pose_graph = true;
    std::size_t minimum_local_anchor_updates = 2;
    int maximum_local_anchor_gap_frames = 45;
    float local_anchor_smoothness_weight = 2.0f;
    float local_anchor_segment_prior_weight = 2.0f;
    float local_anchor_huber_translation_m = 0.08f;
    float local_anchor_huber_rotation_deg = 1.0f;
    float maximum_local_anchor_correction_m = 0.25f;
    float maximum_local_anchor_correction_deg = 3.0f;
};

struct SessionSubmapReport {
    std::size_t input_observations = 0;
    std::size_t stored_observations = 0;
    std::size_t invalid_observations = 0;
    std::size_t unanchored_observations = 0;
    std::size_t capacity_rejections = 0;
    std::size_t segments_opened = 0;
    std::size_t segments_closed = 0;
    std::size_t segments_committed = 0;
    std::size_t segments_rejected_short = 0;
    std::size_t segments_rejected_quality = 0;
    std::size_t local_anchor_control_points = 0;
    std::size_t local_anchor_controls_smoothed = 0;
    std::size_t segments_locally_refined = 0;
    std::size_t observations_using_local_anchor_controls = 0;
    std::size_t observations_locally_refined = 0;
    std::size_t observations_using_segment_transform = 0;
    std::size_t observations_local_anchor_limited = 0;
    float maximum_local_anchor_correction_m = 0.0f;
    float maximum_local_anchor_correction_deg = 0.0f;
    float maximum_local_anchor_smoothing_m = 0.0f;
    float maximum_local_anchor_smoothing_deg = 0.0f;
    std::size_t committed_observations = 0;
};

class SessionSubmapAccumulator {
public:
    explicit SessionSubmapAccumulator(
        SessionSubmapConfig config = SessionSubmapConfig());

    // Update the transform associated with the current local-map segment.
    // Passing stable=false closes the active segment and prevents subsequent
    // local observations from being stored until a stable bridge returns.
    bool UpdateBridge(uint64_t generation,
                      bool stable,
                      const Sophus::SE3f& map_from_local,
                      float translation_rmse_m,
                      float rotation_rmse_deg,
                      int frame_index,
                      bool accepted_anchor_this_frame,
                      float map_from_local_scale = 1.0f);

    std::size_t AddLocalObservations(
        const LocalVisualFeatureObservationVector& observations);

    // Finalize the current segment, transform only qualified segments into
    // the persistent map frame, then release the session buffers.
    bool Drain(VisualFeatureObservationVector* output,
               SessionSubmapReport* report = nullptr);

    void CloseActiveSegment();
    bool HasActiveSegment() const { return mHasActiveSegment; }
    std::size_t StoredObservationCount() const {
        return mStoredObservationCount;
    }
    std::size_t ClosedSegmentCount() const { return mSegments.size(); }
    const SessionSubmapReport& Totals() const { return mTotals; }

private:
    struct BridgeControlPoint {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Sophus::SE3f map_from_local = Sophus::SE3f();
        float map_from_local_scale = 1.0f;
        float translation_rmse_m = 0.0f;
        float rotation_rmse_deg = 0.0f;
        int frame_index = -1;
    };

    using BridgeControlPointVector = std::vector<
        BridgeControlPoint,
        Eigen::aligned_allocator<BridgeControlPoint>>;

    struct Segment {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        uint64_t generation = 0;
        uint64_t segment_id = 0;
        Sophus::SE3f initial_map_from_local = Sophus::SE3f();
        Sophus::SE3f map_from_local = Sophus::SE3f();
        float initial_map_from_local_scale = 1.0f;
        float map_from_local_scale = 1.0f;
        float maximum_translation_rmse_m = 0.0f;
        float maximum_rotation_rmse_deg = 0.0f;
        int first_frame_index = -1;
        int last_frame_index = -1;
        int last_observation_frame_index = -1;
        double last_observation_timestamp = -1.0;
        int observation_frame_count = 0;
        std::size_t accepted_anchor_updates = 0;
        BridgeControlPointVector anchor_controls;
        LocalVisualFeatureObservationVector observations;
    };

    using SegmentVector = std::vector<
        Segment, Eigen::aligned_allocator<Segment>>;

    bool StartSegment(uint64_t generation,
                      const Sophus::SE3f& map_from_local,
                      float translation_rmse_m,
                      float rotation_rmse_deg,
                      int frame_index,
                      bool accepted_anchor_this_frame,
                      float map_from_local_scale);
    static bool ValidTransform(const Sophus::SE3f& transform);
    static float RotationDistanceDeg(const Sophus::SE3f& left,
                                     const Sophus::SE3f& right);
    bool RefinedBridgeForObservation(
        const Segment& segment,
        const BridgeControlPointVector& controls,
        const LocalVisualFeatureObservation& observation,
        Sophus::SE3f* map_from_local,
        float* map_from_local_scale,
        float* translation_rmse_m,
        float* rotation_rmse_deg,
        bool* correction_limited = nullptr) const;
    bool SmoothAnchorControls(
        const Segment& segment,
        BridgeControlPointVector* controls,
        float* maximum_translation_adjustment_m,
        float* maximum_rotation_adjustment_deg) const;
    static Sophus::SE3f InterpolateTransform(
        const Sophus::SE3f& left,
        const Sophus::SE3f& right,
        float ratio);
    static void AddAnchorControl(
        Segment* segment,
        const Sophus::SE3f& map_from_local,
        float map_from_local_scale,
        float translation_rmse_m,
        float rotation_rmse_deg,
        int frame_index);

    SessionSubmapConfig mConfig;
    SegmentVector mSegments;
    Segment mActiveSegment;
    bool mHasActiveSegment = false;
    uint64_t mNextSegmentId = 1;
    std::size_t mStoredObservationCount = 0;
    SessionSubmapReport mTotals;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_SESSION_SUBMAP_H
