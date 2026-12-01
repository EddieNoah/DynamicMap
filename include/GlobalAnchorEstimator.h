#ifndef ORB_SLAM3_GLOBAL_ANCHOR_ESTIMATOR_H
#define ORB_SLAM3_GLOBAL_ANCHOR_ESTIMATOR_H

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>

namespace ORB_SLAM3 {

// The bridge is deliberately kept separate from the navigation state
// machine.  A prior-map PnP result is an anchor measurement; it is not
// allowed to replace the local VIO pose until several mutually consistent
// measurements have been seen.
enum class GlobalAnchorState : uint8_t {
    UNINITIALIZED = 0,
    WARMING = 1,
    STABLE = 2,
    DEGRADED = 3
};

const char* GlobalAnchorStateName(GlobalAnchorState state);

struct GlobalAnchorConfig {
    std::size_t window_size = 8;
    int minimum_anchors = 3;
    int stable_updates = 2;
    int minimum_inliers = 12;
    float maximum_reprojection_rmse_px = 8.0f;

    // A candidate that jumps by more than either bound is treated as a bad
    // anchor.  The previous estimate is retained while the estimator is in
    // DEGRADED state.
    float maximum_translation_jump_m = 1.5f;
    float maximum_rotation_jump_deg = 25.0f;

    // Residual limits used to decide whether the window is internally
    // consistent enough to drive the global pose output.
    float maximum_translation_residual_m = 0.20f;
    float maximum_rotation_residual_deg = 5.0f;

    // SE(3) candidates can agree over a short interval even when the local
    // trajectory has a common scale error.  Keep a longer camera-centre
    // history and require metric motion to agree before exposing the bridge.
    std::size_t scale_window_size = 30;
    std::size_t minimum_scale_pairs = 6;
    float minimum_scale_baseline_m = 0.50f;
    float minimum_scale = 0.75f;
    float maximum_scale = 1.30f;
    float maximum_scale_mad = 0.05f;

    // A monocular SLAM map can have a valid trajectory before its inertial
    // metric scale is finalized.  In that case the rigid part of
    // T_map_from_local changes with the camera position, while one Sim(3)
    // still explains all anchor camera centres.  Enable this path for the
    // online bridge, but keep the old rigid checks for callers that do not
    // opt in.
    bool allow_pre_metric_similarity = false;

    // Finalized-map replay can validate metric scale with one similarity fit
    // over the bounded scale window. This avoids treating many correlated,
    // short-baseline distance ratios as independent measurements. Online
    // navigation keeps the established pairwise-MAD policy unless explicitly
    // enabled by its caller.
    bool use_similarity_scale_fit = false;
    float maximum_similarity_rmse_m = 0.10f;

    // A persistent alternative anchor is allowed to start a new bridge
    // generation after this many rejected measurements.  This handles an
    // actual SLAM-map reset or loop-closure without accepting one isolated
    // outlier.
    int reanchor_after_rejections = 4;

    // Prior matches can be sparse.  A bridge is marked DEGRADED only after a
    // prolonged gap without an anchor, rather than after one missed frame.
    int maximum_anchor_gap_frames = 45;

    // Once a bridge has reached STABLE, keep its last stable transform for a
    // bounded period while SLAM continues to track but new prior-map anchors
    // are temporarily unavailable.  This is deliberately separate from the
    // anchor watchdog above: a degraded bridge may still provide a useful
    // short-term global pose, but it must not be used forever.
    int maximum_propagation_gap_frames = 90;
};

struct GlobalAnchorObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Sophus::SE3f prior_camera_from_map = Sophus::SE3f();
    Sophus::SE3f slam_camera_from_local = Sophus::SE3f();
    int inliers = 0;
    float reprojection_rmse_px = 0.0f;
    int frame_index = -1;
    double timestamp = -1.0;
};

struct GlobalAnchorUpdate {
    bool accepted = false;
    bool rejected = false;
    bool became_stable = false;
    bool became_degraded = false;
    bool reset_generation = false;
    float candidate_translation_jump_m = 0.0f;
    float candidate_rotation_jump_deg = 0.0f;
    float translation_rmse_m = 0.0f;
    float rotation_rmse_deg = 0.0f;
    bool scale_observable = false;
    bool scale_validated = false;
    float estimated_scale = 0.0f;
    float scale_mad = 0.0f;
    bool similarity_fit_valid = false;
    float similarity_scale = 0.0f;
    float similarity_rmse_m = 0.0f;
    std::size_t scale_pair_count = 0;
    float local_trajectory_span_m = 0.0f;
    float prior_trajectory_span_m = 0.0f;
    std::size_t window_size = 0;
    std::size_t consecutive_rejections = 0;
    uint64_t generation = 0;
    GlobalAnchorState state = GlobalAnchorState::UNINITIALIZED;
    std::string rejection_reason;
};

class GlobalAnchorEstimator {
public:
    explicit GlobalAnchorEstimator(
        GlobalAnchorConfig config = GlobalAnchorConfig());

    // Adds one prior-map/SLAM pose pair.  The return value is true only when
    // the pair passed validation and was incorporated into the window.
    bool AddAnchor(const GlobalAnchorObservation& observation,
                   GlobalAnchorUpdate* update = nullptr);

    // Advance the no-anchor watchdog by one input frame.  This does not
    // change the transform, but can move a stable estimate to DEGRADED after
    // a long prior-map outage.
    void Tick();

    bool Valid() const { return mHasEstimate; }
    bool Stable() const {
        return mHasEstimate && mState == GlobalAnchorState::STABLE;
    }
    // True when a previously stable local-to-map transform can still be used
    // for a bounded SLAM-only propagation interval.  This remains false for
    // an initial warming bridge and after a confirmed coordinate-generation
    // reset.
    bool CanPropagate() const;
    GlobalAnchorState State() const { return mState; }
    const GlobalAnchorConfig& Config() const { return mConfig; }
    std::size_t WindowSize() const { return mWindow.size(); }
    std::size_t ConsecutiveRejections() const {
        return mConsecutiveRejections;
    }
    int FramesSinceAnchor() const { return mFramesSinceAnchor; }
    int FramesSincePropagationAnchor() const {
        return mFramesSincePropagationAnchor;
    }
    uint64_t Generation() const { return mGeneration; }
    float TranslationRmseM() const { return mTranslationRmseM; }
    float RotationRmseDeg() const { return mRotationRmseDeg; }
    bool ScaleObservable() const { return mScaleObservable; }
    bool ScaleValidated() const { return mScaleValidated; }
    float EstimatedScale() const { return mEstimatedScale; }
    float ScaleMad() const { return mScaleMad; }
    float SimilarityScale() const { return mSimilarityScale; }
    float SimilarityRmseM() const { return mSimilarityRmseM; }
    bool SimilarityFitValid() const { return mSimilarityFitValid; }
    std::size_t ScalePairCount() const { return mScalePairCount; }
    std::size_t ScaleWindowSize() const { return mScaleWindow.size(); }
    float LocalTrajectorySpanM() const { return mLocalTrajectorySpanM; }
    float PriorTrajectorySpanM() const { return mPriorTrajectorySpanM; }
    const Eigen::Matrix3f& TranslationCovarianceM2() const {
        return mTranslationCovarianceM2;
    }
    const Eigen::Matrix3f& RotationCovarianceRad2() const {
        return mRotationCovarianceRad2;
    }

    // Returns T_map_from_local.  The identity is returned when no candidate
    // has ever been accepted; callers should use Stable() before using it
    // for navigation or map-update submission.
    Sophus::SE3f MapFromLocal() const;

    // Returns the rigid part [R,t] of x_map = s R x_local + t. The matching
    // scale is returned by SimilarityScale(). Callers must apply both parts.
    Sophus::SE3f SimilarityMapFromLocal() const;
    // Scale paired with SimilarityMapFromLocal(). Returns one unless a
    // complete, validated similarity estimate is available.
    float MapFromLocalScale() const;

    // A provisional similarity is available once the anchor window contains
    // enough consistent measurements. If the local trajectory has no usable
    // baseline yet, this bootstraps with the rigid part of the anchor fit and
    // unit scale; once motion makes a Sim(3) fit observable, the same API
    // returns that scale. This is intentionally separate from the strict
    // metric API: callers may constrain the live tracker, but must not use it
    // for permanent map-frame changes or map updates.
    bool ProvisionalSimilarityUsable() const;
    Sophus::SE3f ProvisionalSimilarityMapFromLocal() const;
    float ProvisionalSimilarityScale() const;

    // Coordinate conversion for live visual factors before metric IMU
    // initialization. Requires an observed scale (never unit-scale fallback)
    // and motion in the measured map frame. Does not grant update eligibility.
    bool VisualBootstrapUsable(float minimum_map_baseline_m = 0.5f) const;

    // A complete scale-validated fit can be useful for bounded trajectory
    // recovery before the repeated STABLE warm-up has completed. This gate
    // requires the strict rigid and similarity residual limits, enough
    // anchors, no rejected alternative, and an explicit maximum age since
    // the last accepted anchor. It never authorizes map updates, changes
    // Stable(), or captures a STABLE propagation transform. With similarity
    // validation enabled, pairwise scale MAD remains diagnostic only.
    // A negative maximum age disables this trajectory-only path; zero
    // permits conversion only on the last accepted-anchor frame.
    bool ValidatedSimilarityTrajectoryUsable(
        int maximum_anchor_age_frames) const;

    // Convert for trajectory output only, returning explicit success so a
    // failed conversion cannot be confused with a valid identity camera pose.
    // Leaves output unchanged on failure and rejects a null output pointer.
    bool TryConvertCameraForValidatedTrajectory(
        const Sophus::SE3f& slam_camera_from_local,
        int maximum_anchor_age_frames,
        Sophus::SE3f* output) const;

    // Convert with the current validated similarity for trajectory output
    // only. Compatibility wrapper: returns identity on conversion failure.
    // Use TryConvertCameraForValidatedTrajectory() when publishing a pose.
    Sophus::SE3f ConvertCameraForValidatedTrajectory(
        const Sophus::SE3f& slam_camera_from_local,
        int maximum_anchor_age_frames) const;

    // Convert the local SLAM camera pose (T_camera_from_local) to a pose in
    // the persistent map frame (T_camera_from_map).
    Sophus::SE3f ConvertCamera(
        const Sophus::SE3f& slam_camera_from_local) const;

    // Convert using the last captured STABLE transform.  Unlike
    // ConvertCamera(), this intentionally ignores a newer WARMING/DEGRADED
    // estimate and is used only for provisional navigation output.
    Sophus::SE3f ConvertCameraForPropagation(
        const Sophus::SE3f& slam_camera_from_local) const;

    // The active SLAM Atlas has been atomically transformed into the
    // persistent reference-map frame.  Clear the old local-to-map samples
    // and start a fresh bridge generation around the identity transform.
    // This is deliberately different from Reset(): after installation the
    // local SLAM coordinates are already global, so propagation remains
    // usable while new absolute matches are collected.
    void AdoptInstalledCoordinateFrame();

    void Reset();

private:
    struct AnchorSample {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Eigen::Matrix3f rotation = Eigen::Matrix3f::Identity();
        Eigen::Vector3f translation = Eigen::Vector3f::Zero();
        Eigen::Quaternionf quaternion = Eigen::Quaternionf::Identity();
        Eigen::Vector3f prior_camera_center = Eigen::Vector3f::Zero();
        Eigen::Vector3f local_camera_center = Eigen::Vector3f::Zero();
        float weight = 1.0f;
        int frame_index = -1;
        double timestamp = -1.0;
    };

    bool MakeCandidate(const GlobalAnchorObservation& observation,
                       AnchorSample* sample,
                       std::string* error) const;
    void Reestimate();
    void ReestimateScale();
    void ResetScaleEvidence();
    void FillUpdate(GlobalAnchorUpdate* update) const;
    static float RotationDistanceDeg(const Eigen::Quaternionf& left,
                                     const Eigen::Quaternionf& right);
    static bool ValidRotation(const Eigen::Matrix3f& rotation);
    void CapturePropagationTransform();
    void InvalidatePropagationTransform();

    GlobalAnchorConfig mConfig;
    std::deque<AnchorSample, Eigen::aligned_allocator<AnchorSample>> mWindow;
    std::deque<AnchorSample, Eigen::aligned_allocator<AnchorSample>>
        mScaleWindow;
    std::deque<AnchorSample, Eigen::aligned_allocator<AnchorSample>>
        mReanchorCandidates;
    bool mHasEstimate = false;
    Eigen::Quaternionf mRotation = Eigen::Quaternionf::Identity();
    Eigen::Vector3f mTranslation = Eigen::Vector3f::Zero();
    GlobalAnchorState mState = GlobalAnchorState::UNINITIALIZED;
    int mStableStreak = 0;
    int mFramesSinceAnchor = 0;
    int mFramesSincePropagationAnchor = 0;
    std::size_t mConsecutiveRejections = 0;
    uint64_t mGeneration = 0;
    float mTranslationRmseM = 0.0f;
    float mRotationRmseDeg = 0.0f;
    bool mScaleObservable = false;
    bool mScaleValidated = false;
    float mEstimatedScale = 0.0f;
    float mScaleMad = 0.0f;
    bool mSimilarityFitValid = false;
    float mSimilarityScale = 0.0f;
    float mSimilarityRmseM = 0.0f;
    Eigen::Quaternionf mSimilarityRotation = Eigen::Quaternionf::Identity();
    Eigen::Vector3f mSimilarityTranslation = Eigen::Vector3f::Zero();
    std::size_t mScalePairCount = 0;
    float mLocalTrajectorySpanM = 0.0f;
    float mPriorTrajectorySpanM = 0.0f;
    Eigen::Matrix3f mTranslationCovarianceM2 = Eigen::Matrix3f::Zero();
    Eigen::Matrix3f mRotationCovarianceRad2 = Eigen::Matrix3f::Zero();
    bool mPropagationAvailable = false;
    bool mInstalledIdentityBridge = false;
    uint64_t mPropagationGeneration = 0;
    Eigen::Quaternionf mPropagationRotation =
        Eigen::Quaternionf::Identity();
    Eigen::Vector3f mPropagationTranslation = Eigen::Vector3f::Zero();
    float mPropagationScale = 1.0f;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_GLOBAL_ANCHOR_ESTIMATOR_H
