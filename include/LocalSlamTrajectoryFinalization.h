#ifndef DYNAMIC_MAP_LOCAL_SLAM_TRAJECTORY_FINALIZATION_H
#define DYNAMIC_MAP_LOCAL_SLAM_TRAJECTORY_FINALIZATION_H

#include "System.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace ORB_SLAM3 {

struct LocalSlamTrajectoryRow {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    int frame_index = -1;
    double timestamp = -1.0;
    int tracking_state = 0;
    uint64_t map_id = std::numeric_limits<uint64_t>::max();
    uint64_t coordinate_revision = 0;
    uint64_t visual_recovery_epoch = 0;
    bool pose_valid = false;
    bool pose_is_unverified_hold = false;
    Sophus::SE3f camera_from_local;
    uint64_t capture_coordinate_revision = 0;
    bool pose_is_finalized = false;
    uint64_t reference_keyframe_id = std::numeric_limits<uint64_t>::max();
    uint64_t resolved_reference_keyframe_id = std::numeric_limits<uint64_t>::max();
    std::size_t reference_parent_hops = 0;
    float frame_reference_translation_m = std::numeric_limits<float>::quiet_NaN();
};

// Resolve the online snapshot in the latest coordinates of its own Atlas
// map. Frame-to-reference offsets and final reference-keyframe poses already
// encode SLAM's backend scale/gravity/BA changes; no prior-map transform is
// needed. Reliability, input identity and hold status remain the online
// facts even when the history's geometric pose can be reconstructed.
inline LocalSlamTrajectoryRow FinalizeLocalSlamTrajectoryRow(
    const LocalSlamTrajectoryRow& captured,
    const FinalizedFramePose* finalized) {
    LocalSlamTrajectoryRow result = captured;
    result.capture_coordinate_revision = captured.coordinate_revision;
    result.pose_is_finalized = false;
    if (!captured.pose_valid || !finalized || !finalized->pose_valid ||
        !std::isfinite(captured.timestamp) ||
        !std::isfinite(finalized->timestamp) ||
        std::abs(captured.timestamp - finalized->timestamp) > 1e-5 ||
        captured.map_id != static_cast<uint64_t>(finalized->map_id) ||
        finalized->coordinate_revision ==
            std::numeric_limits<uint64_t>::max() ||
        !finalized->camera_from_world.matrix().allFinite()) {
        // An unresolved or foreign-map row remains explicitly in its
        // captured generation. Never relabel stale geometry as finalized.
        return result;
    }
    result.camera_from_local = finalized->camera_from_world;
    result.coordinate_revision = finalized->coordinate_revision;
    result.reference_keyframe_id = finalized->reference_keyframe_id;
    result.resolved_reference_keyframe_id = finalized->resolved_reference_keyframe_id;
    result.reference_parent_hops = finalized->reference_parent_hops;
    result.frame_reference_translation_m = finalized->frame_reference_translation_m;
    result.pose_is_finalized = true;
    return result;
}

}  // namespace ORB_SLAM3

#endif  // DYNAMIC_MAP_LOCAL_SLAM_TRAJECTORY_FINALIZATION_H
