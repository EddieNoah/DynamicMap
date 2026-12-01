#ifndef ORB_SLAM3_TRAJECTORY_SCALE_CORRECTION_H
#define ORB_SLAM3_TRAJECTORY_SCALE_CORRECTION_H

#include <sophus/se3.hpp>
#include <list>
#include <cstddef>

namespace ORB_SLAM3 {

class KeyFrame;
class Map;

// Resolve the same archived reference in Tracking and final export. The
// caller holds the map-update lock (or has stopped the mapping workers).
// A null target permits detached reset-map history; a non-null target must
// own the surviving reference. Outputs remain untouched on failure.
bool ResolveTrajectoryReferencePose(
    KeyFrame* reference, Map* target_map,
    Sophus::SE3f* reference_from_world,
    KeyFrame** surviving_reference = nullptr,
    std::size_t* parent_hops = nullptr);

// Bind a known current/window pose directly to the surviving reference.
// Never use a culled keyframe's frozen absolute pose to create a new offset.
// The offset and reference change together only after complete validation.
bool BindTrajectoryFramePose(
    Sophus::SE3f& frame_from_reference, KeyFrame*& reference,
    Map* target_map, const Sophus::SE3f& camera_from_world);

// Re-express archived frame offsets and culled-keyframe parent offsets after
// the target map has been rescaled. The caller holds target_map's
// mMutexMapUpdate and excludes concurrent changes to the trajectory lists.
// Relative rotations and world translation cancel; only translation scales.
// A culled keyframe may retain its pre-merge Map pointer, so ownership follows
// the complete parent chain to its surviving keyframe, as in trajectory export.
void ScaleTrajectoryHistory(
    std::list<Sophus::SE3f>& relative_frame_poses,
    const std::list<KeyFrame*>& references,
    const std::list<bool>& lost,
    Map* target_map,
    float scale);

// Preserve an accepted window correction in the stored frame-to-reference
// offset. Resolve culled references through their surviving parent before
// updating; foreign or malformed chains leave the offset unchanged. The
// caller holds target_map's update lock and owns the trajectory lists.
bool UpdateTrajectoryFrameOffset(
    Sophus::SE3f& frame_from_reference,
    KeyFrame* reference,
    Map* target_map,
    const Sophus::SE3f& optimized_camera_from_world);

}  // namespace ORB_SLAM3

#endif
