#ifndef DYNAMIC_MAP_SLAM_COORDINATE_RESET_H
#define DYNAMIC_MAP_SLAM_COORDINATE_RESET_H

#include <cstdint>

namespace ORB_SLAM3 {

// Events that break short-term pose continuity while processing a frame.
// Only events that can change the map's world coordinates invalidate an
// already installed Atlas-to-reference relationship.
enum class SlamCoordinateResetCause : std::uint8_t {
    NONE = 0,
    SNAPSHOT_MISSING,
    VISUAL_RECOVERY,
    POSE_JUMP,
    MAP_CHANGED,
    COORDINATE_REVISION_CHANGED,
    INITIAL_KEYFRAME_CHANGED,
    METRIC_SCALE_LOST,
    IMU_BA2_COMPLETED,
    SNAPSHOT_INVALIDATED
};

struct SlamCoordinateResetEffect {
    bool reset_bridge = false;
    bool invalidate_atlas_reference = false;
};

inline SlamCoordinateResetEffect SlamCoordinateResetEffectFor(
    SlamCoordinateResetCause cause) noexcept {
    switch (cause) {
        case SlamCoordinateResetCause::VISUAL_RECOVERY:
        case SlamCoordinateResetCause::POSE_JUMP:
            return {true, false};

        case SlamCoordinateResetCause::SNAPSHOT_MISSING:
        case SlamCoordinateResetCause::MAP_CHANGED:
        case SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED:
        case SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED:
        case SlamCoordinateResetCause::METRIC_SCALE_LOST:
        case SlamCoordinateResetCause::IMU_BA2_COMPLETED:
        case SlamCoordinateResetCause::SNAPSHOT_INVALIDATED:
            return {true, true};

        case SlamCoordinateResetCause::NONE:
            return {};
    }
    return {};
}

inline const char* SlamCoordinateResetCauseName(
    SlamCoordinateResetCause cause) noexcept {
    switch (cause) {
        case SlamCoordinateResetCause::SNAPSHOT_MISSING:
            return "slam_snapshot_missing";
        case SlamCoordinateResetCause::VISUAL_RECOVERY:
            return "slam_visual_recovery";
        case SlamCoordinateResetCause::POSE_JUMP:
            return "slam_pose_jump";
        case SlamCoordinateResetCause::MAP_CHANGED:
            return "slam_map_changed";
        case SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED:
            return "slam_coordinate_revision";
        case SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED:
            return "slam_initial_keyframe_changed";
        case SlamCoordinateResetCause::METRIC_SCALE_LOST:
            return "slam_metric_scale_lost";
        case SlamCoordinateResetCause::IMU_BA2_COMPLETED:
            return "slam_imu_ba2_completed";
        case SlamCoordinateResetCause::SNAPSHOT_INVALIDATED:
            return "slam_snapshot_invalidated";
        case SlamCoordinateResetCause::NONE:
            return "none";
    }
    return "none";
}

// These events may change the numeric coordinates of a pose while retaining
// the same physical Atlas trajectory.  The event frame itself must not be
// interpreted as robot motion, but it can start a new relative-motion chain
// from the last persistent-frame pose.
inline bool SlamCoordinateResetPreservesPoseContinuity(
    SlamCoordinateResetCause cause) noexcept {
    return cause == SlamCoordinateResetCause::POSE_JUMP ||
           cause == SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED ||
           cause == SlamCoordinateResetCause::IMU_BA2_COMPLETED;
}

// Whether the live Atlas pose can be read directly as a persistent-map pose.
// Short-term bridge resets are intentionally absent from this decision: a
// pose jump or visual recovery does not undo an already installed world frame.
inline bool SlamAtlasPoseIsInReferenceFrame(
    bool atlas_reference_installed,
    bool current_map_matches,
    bool current_map_id_matches) noexcept {
    return atlas_reference_installed && current_map_matches &&
        current_map_id_matches;
}

class SlamCoordinateResetState {
public:
    void Observe(SlamCoordinateResetCause cause) noexcept {
        const SlamCoordinateResetEffect effect =
            SlamCoordinateResetEffectFor(cause);
        mResetBridge = mResetBridge || effect.reset_bridge;
        mInvalidateAtlasReference = mInvalidateAtlasReference ||
            effect.invalidate_atlas_reference;
        if (mPrimaryCause == SlamCoordinateResetCause::NONE &&
            effect.reset_bridge) {
            mPrimaryCause = cause;
        }
        mObservedCauses |= (std::uint32_t{1} <<
                            static_cast<std::uint8_t>(cause));
    }

    bool ResetBridge() const noexcept { return mResetBridge; }

    bool InvalidateAtlasReference() const noexcept {
        return mInvalidateAtlasReference;
    }

    SlamCoordinateResetCause PrimaryCause() const noexcept {
        return mPrimaryCause;
    }

    bool Observed(SlamCoordinateResetCause cause) const noexcept {
        return (mObservedCauses &
                (std::uint32_t{1} << static_cast<std::uint8_t>(cause))) != 0;
    }

    const char* PrimaryReason() const noexcept {
        return SlamCoordinateResetCauseName(mPrimaryCause);
    }

private:
    bool mResetBridge = false;
    bool mInvalidateAtlasReference = false;
    SlamCoordinateResetCause mPrimaryCause =
        SlamCoordinateResetCause::NONE;
    std::uint32_t mObservedCauses = 0;
};

// A relative map-match factor is a measurement in the active local SLAM
// coordinates.  When Tracking accepts and applies it in independent mode, a
// large pose correction on that frame is explained by the factor rather than
// evidence that the local coordinate generation changed.
inline bool SlamRelativeMapConstraintExplainsPoseJump(
    bool independent_coordinate_mode,
    bool constraint_accepted,
    bool constraint_applied) noexcept {
    return independent_coordinate_mode && constraint_accepted &&
        constraint_applied;
}

// After a coordinate revision the old relative anchor must be discarded.
// A finite inertial prediction can provide the arbitrary local origin for a
// new pair of scene matches even while visual tracking is RECENTLY_LOST (3).
// This only seeds a relative measurement: it neither accepts the predicted
// pose as visual evidence nor makes it eligible for a map update.
inline bool SlamRelativeAnchorCanUsePrediction(
    bool independent_coordinate_mode,
    int tracking_state,
    bool pose_valid,
    bool pose_is_unverified_hold,
    bool imu_initialized,
    bool imu_state_valid) noexcept {
    return independent_coordinate_mode && tracking_state == 3 &&
        pose_valid && !pose_is_unverified_hold && imu_initialized &&
        imu_state_valid;
}

// A pose jump or a short tracking outage can break the propagation bridge
// without changing the local map's coordinate system.  Preserve a relative
// map-match anchor only for that narrow case; map, revision, scale, keyframe,
// or snapshot invalidations still require a fresh anchor.
inline bool SlamRelativeAnchorShouldBeCleared(
    const SlamCoordinateResetState& reset,
    bool independent_coordinate_mode,
    bool anchor_valid,
    bool active_map_valid,
    std::uint64_t anchor_map_id,
    std::uint64_t anchor_coordinate_revision,
    std::uint64_t active_map_id,
    std::uint64_t active_coordinate_revision) noexcept {
    const bool sameLocalCoordinates = anchor_valid && active_map_valid &&
        anchor_map_id == active_map_id &&
        anchor_coordinate_revision == active_coordinate_revision;
    if (!sameLocalCoordinates) return true;
    if (!reset.ResetBridge()) return false;

    const bool poseJumpOnly =
        reset.Observed(SlamCoordinateResetCause::POSE_JUMP) &&
        !reset.Observed(SlamCoordinateResetCause::VISUAL_RECOVERY) &&
        !reset.InvalidateAtlasReference();
    return !(independent_coordinate_mode && poseJumpOnly);
}

// An optimizer may revise poses inside an Atlas that has already been placed
// in the persistent map frame.  Preserve that installed relationship for a
// same-Atlas pose correction, but never across map replacement,
// reinitialization, metric loss, VIBA2 rescaling, or an invalid snapshot.
inline bool SlamInstalledAtlasCorrectionPreservesReference(
    const SlamCoordinateResetState& reset,
    bool same_installed_atlas) noexcept {
    return same_installed_atlas &&
        (reset.Observed(SlamCoordinateResetCause::POSE_JUMP) ||
         reset.Observed(
             SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED)) &&
        !reset.Observed(SlamCoordinateResetCause::MAP_CHANGED) &&
        !reset.Observed(SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED) &&
        !reset.Observed(SlamCoordinateResetCause::METRIC_SCALE_LOST) &&
        !reset.Observed(SlamCoordinateResetCause::IMU_BA2_COMPLETED) &&
        !reset.Observed(SlamCoordinateResetCause::SNAPSHOT_MISSING) &&
        !reset.Observed(SlamCoordinateResetCause::SNAPSHOT_INVALIDATED);
}

}  // namespace ORB_SLAM3

#endif  // DYNAMIC_MAP_SLAM_COORDINATE_RESET_H
