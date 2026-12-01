#ifndef ORB_SLAM3_EXPLORATION_SUBMAP_H
#define ORB_SLAM3_EXPLORATION_SUBMAP_H

#include "ImuTypes.h"
#include "GlobalAnchorEstimator.h"
#include "SessionSubmap.h"

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// A value-only copy of one tracked image feature.  The archive deliberately
// contains no ORB-SLAM pointers, so it remains valid after Atlas updates.
struct ExplorationSubmapFeature {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector2f pixel = Eigen::Vector2f::Zero();
    Eigen::Vector3f local_position = Eigen::Vector3f::Zero();
    cv::Mat descriptor;  // 1 x 32, CV_8U
    uint64_t track_id = kInvalidVisualTrackId;
    int octave = -1;
    bool has_local_position = false;
};

using ExplorationSubmapFeatureVector = std::vector<
    ExplorationSubmapFeature,
    Eigen::aligned_allocator<ExplorationSubmapFeature>>;

struct ExplorationSubmapFrame {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    int frame_index = -1;
    double timestamp = -1.0;
    uint64_t map_id = 0;
    uint64_t coordinate_revision = 0;
    uint64_t visual_recovery_epoch = 0;
    uint64_t bridge_generation = 0;
    bool pose_valid = false;
    bool metric_ready = false;
    bool bridge_stable = false;
    bool map_update_eligible = false;
    bool has_anchor = false;
    // Marks a pose-jump discontinuity immediately before this frame. It is
    // distinct from coordinate_revision because an installed Atlas may keep
    // its generation while its published camera pose jumps.
    bool pose_jump_reset = false;
    Sophus::SE3f camera_from_local = Sophus::SE3f();
    Sophus::SE3f map_from_local = Sophus::SE3f();
    float map_from_local_scale = 1.0f;
    Sophus::SE3f prior_camera_from_map = Sophus::SE3f();
    Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
    IMU::Bias imu_bias;
    bool velocity_valid = false;
    bool imu_bias_valid = false;
    int anchor_inliers = 0;
    float anchor_reprojection_rmse_px = 0.0f;
    std::vector<IMU::Point, Eigen::aligned_allocator<IMU::Point>> imu_samples;
    ExplorationSubmapFeatureVector features;
    LocalVisualFeatureObservationVector observations;
};

using ExplorationSubmapFrameVector = std::vector<
    ExplorationSubmapFrame,
    Eigen::aligned_allocator<ExplorationSubmapFrame>>;

// A value-only copy of one final backend trajectory pose. Keeping this type
// independent of System.h avoids a header cycle while allowing the sidecar
// audit to consume poses reconstructed from the latest keyframe graph.
struct ExplorationSubmapFinalPose {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    double timestamp = -1.0;
    uint64_t map_id = 0;
    bool lost = true;
    Sophus::SE3f camera_from_world = Sophus::SE3f();
};

using ExplorationSubmapFinalPoseVector = std::vector<
    ExplorationSubmapFinalPose,
    Eigen::aligned_allocator<ExplorationSubmapFinalPose>>;

// Final local-map landmark coordinates captured after the backend has
// finished.  The sidecar stores track IDs, so this small value type lets the
// finalized replay replace stale online MapPoint snapshots without exposing
// Atlas pointers or tying the archive to System.h.
struct ExplorationSubmapFinalLandmark {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    uint64_t id = kInvalidVisualTrackId;
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    uint32_t observations = 0;
};

using ExplorationSubmapFinalLandmarkVector = std::vector<
    ExplorationSubmapFinalLandmark,
    Eigen::aligned_allocator<ExplorationSubmapFinalLandmark>>;

struct ExplorationSubmapObservationReport {
    std::size_t input_frames = 0;
    std::size_t finalized_pose_matches = 0;
    std::size_t finalized_pose_misses = 0;
    std::size_t finalized_pose_lost = 0;
    std::size_t finalized_pose_wrong_map = 0;
    std::size_t valid_bridge_groups = 0;
    std::size_t stable_bridge_groups = 0;
    std::size_t stable_frames = 0;
    std::size_t input_observations = 0;
    std::size_t output_observations = 0;
    std::size_t missing_final_landmarks = 0;
    std::size_t rejected_geometry = 0;
};

struct ExplorationSubmapReport {
    std::size_t frames = 0;
    std::size_t pose_valid_frames = 0;
    std::size_t anchored_frames = 0;
    std::size_t metric_ready_frames = 0;
    std::size_t map_update_eligible_frames = 0;
    std::size_t features = 0;
    std::size_t observations = 0;
    std::size_t imu_samples = 0;
    std::size_t map_generations = 0;
};

// Result of re-evaluating one locally contiguous exploration segment.  This
// is deliberately diagnostic only: it does not mutate the sidecar or the
// persistent feature map.
struct ExplorationSubmapBridgeResult {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    uint64_t map_id = 0;
    uint64_t coordinate_revision = 0;
    uint64_t bridge_generation = 0;
    std::size_t first_frame_slot = 0;
    std::size_t last_frame_slot = 0;
    int first_frame_index = -1;
    int last_frame_index = -1;
    std::size_t frames = 0;
    std::size_t anchor_frames = 0;
    std::size_t accepted_anchors = 0;
    std::size_t rejected_anchors = 0;
    std::size_t finalized_pose_matches = 0;
    std::size_t finalized_pose_misses = 0;
    std::size_t finalized_pose_lost = 0;
    std::size_t finalized_pose_wrong_map = 0;
    bool valid = false;
    bool stable = false;
    bool scale_observable = false;
    bool scale_validated = false;
    uint64_t estimator_generation = 0;
    std::size_t estimator_window_size = 0;
    float translation_rmse_m = 0.0f;
    float rotation_rmse_deg = 0.0f;
    float estimated_scale = 0.0f;
    float scale_mad = 0.0f;
    bool similarity_fit_valid = false;
    float similarity_scale = 0.0f;
    float similarity_rmse_m = 0.0f;
    Sophus::SE3f map_from_local = Sophus::SE3f();
    float map_from_local_scale = 1.0f;
    std::string last_rejection_reason;
};

using ExplorationSubmapBridgeResultVector = std::vector<
    ExplorationSubmapBridgeResult,
    Eigen::aligned_allocator<ExplorationSubmapBridgeResult>>;

// Sidecar archive for the exploratory local map.  It is intentionally
// independent from .vmap: an unanchored exploration segment must survive a
// failed update and must never mutate the trusted reference map.
class ExplorationSubmap {
public:
    bool AddFrame(ExplorationSubmapFrame frame, std::string* error = nullptr);

    // Bind the finalized session candidate to the exact prefix of the prior
    // feature map against which it was localized.  The complete local scan
    // remains in Frames(); these observations contain the backend-finalized,
    // map-frame geometry that may be audited and merged in a later process.
    bool SetFinalizedUpdateCandidate(
        std::size_t referenceFeatureCount,
        uint64_t referencePrefixFingerprint,
        VisualFeatureObservationVector observations,
        std::string* error = nullptr);

    bool SaveAtomic(const std::string& path,
                   std::string* error = nullptr) const;
    static bool Load(const std::string& path,
                     ExplorationSubmap* output,
                     std::string* error = nullptr);

    const ExplorationSubmapFrameVector& Frames() const { return mFrames; }
    std::size_t Size() const { return mFrames.size(); }
    ExplorationSubmapReport Report() const;
    bool HasFinalizedUpdateCandidate() const {
        return mHasFinalizedUpdateCandidate;
    }
    std::size_t ReferenceFeatureCount() const {
        return mReferenceFeatureCount;
    }
    uint64_t ReferencePrefixFingerprint() const {
        return mReferencePrefixFingerprint;
    }
    const VisualFeatureObservationVector& FinalizedUpdateCandidate() const {
        return mFinalizedUpdateCandidate;
    }

    // Re-estimate the local-to-reference bridge from the archived anchor
    // frames. Segments are split whenever one of the three coordinate keys
    // changes, so an anchor from a different local generation can never be
    // mixed into the same SE(3) estimate. The method is read-only.
    bool EvaluateBridges(
        const GlobalAnchorConfig& config,
        ExplorationSubmapBridgeResultVector* output,
        std::string* error = nullptr) const;

    // Re-evaluate bridges with the final backend trajectory. The archived
    // online local pose is replaced by the pose matched by timestamp; lost,
    // non-finite, missing, and wrong-map poses are excluded. This is
    // read-only and does not mutate either archive.
    bool EvaluateBridges(
        const GlobalAnchorConfig& config,
        const ExplorationSubmapFinalPoseVector& finalizedPoses,
        ExplorationSubmapBridgeResultVector* output,
        std::string* error = nullptr,
        double timestampTolerance = 1e-5) const;

    // Rebuild persistent-map observations from the final backend trajectory
    // and final local MapPoint coordinates. Only stable, timestamp-matched
    // bridge segments are emitted. This is read-only and is intentionally
    // separate from map commit so callers can audit the result first.
    bool BuildFinalizedObservations(
        const GlobalAnchorConfig& config,
        const ExplorationSubmapFinalPoseVector& finalizedPoses,
        const ExplorationSubmapFinalLandmarkVector& finalizedLandmarks,
        VisualFeatureObservationVector* output,
        ExplorationSubmapObservationReport* report = nullptr,
        std::string* error = nullptr,
        double timestampTolerance = 1e-5) const;

    void Clear() {
        mFrames.clear();
        mHasFinalizedUpdateCandidate = false;
        mReferenceFeatureCount = 0;
        mReferencePrefixFingerprint = 0;
        mFinalizedUpdateCandidate.clear();
    }

private:
    ExplorationSubmapFrameVector mFrames;
    bool mHasFinalizedUpdateCandidate = false;
    std::size_t mReferenceFeatureCount = 0;
    uint64_t mReferencePrefixFingerprint = 0;
    VisualFeatureObservationVector mFinalizedUpdateCandidate;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_EXPLORATION_SUBMAP_H
