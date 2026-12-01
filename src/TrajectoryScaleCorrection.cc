#include "TrajectoryScaleCorrection.h"
#include "KeyFrame.h"
#include "Map.h"

#include <cmath>
#include <unordered_set>
#include <vector>

namespace ORB_SLAM3 {

bool ResolveTrajectoryReferencePose(
    KeyFrame* reference, Map* target_map,
    Sophus::SE3f* reference_from_world,
    KeyFrame** surviving_reference, std::size_t* parent_hops) {
    if(!reference_from_world) return false;
    Sophus::SE3f resolved;
    std::unordered_set<KeyFrame*> visited;
    std::size_t hops = 0;
    while(reference && reference->isBad()) {
        if(!visited.insert(reference).second ||
           !reference->mTcp.matrix().allFinite()) return false;
        resolved = resolved * reference->mTcp;
        reference = reference->GetParent();
        ++hops;
    }
    if(!reference || (target_map && reference->GetMap() != target_map))
        return false;
    resolved = resolved * reference->GetPose();
    if(!resolved.matrix().allFinite()) return false;
    *reference_from_world = resolved;
    if(surviving_reference) *surviving_reference = reference;
    if(parent_hops) *parent_hops = hops;
    return true;
}

bool BindTrajectoryFramePose(
    Sophus::SE3f& frame_from_reference, KeyFrame*& reference,
    Map* target_map, const Sophus::SE3f& camera_from_world) {
    if(!target_map || !camera_from_world.matrix().allFinite()) return false;
    Sophus::SE3f reference_from_world;
    KeyFrame* surviving = nullptr;
    if(!ResolveTrajectoryReferencePose(reference, target_map,
                                      &reference_from_world, &surviving))
        return false;
    const Sophus::SE3f corrected = camera_from_world * surviving->GetPoseInverse();
    if(!corrected.matrix().allFinite()) return false;
    frame_from_reference = corrected;
    reference = surviving;
    return true;
}

bool UpdateTrajectoryFrameOffset(
    Sophus::SE3f& frame_from_reference,
    KeyFrame* reference,
    Map* target_map,
    const Sophus::SE3f& optimized_camera_from_world) {
    if(!target_map || !optimized_camera_from_world.matrix().allFinite())
        return false;
    Sophus::SE3f reference_from_world;
    if(!ResolveTrajectoryReferencePose(reference, target_map,
                                      &reference_from_world)) return false;
    const Sophus::SE3f corrected = optimized_camera_from_world *
        reference_from_world.inverse();
    if(!corrected.matrix().allFinite()) return false;
    frame_from_reference = corrected;
    return true;
}

void ScaleTrajectoryHistory(
    std::list<Sophus::SE3f>& relative_frame_poses,
    const std::list<KeyFrame*>& references,
    const std::list<bool>& lost,
    Map* target_map,
    float scale) {
    if(!target_map || !std::isfinite(scale) || scale <= 0.0f || scale == 1.0f)
        return;

    // Many frames share a culled reference or an intermediate ancestor. Its
    // stored transform belongs to the keyframe, so update it once per world
    // rescaling, rather than once for each frame that traverses it.
    std::unordered_set<KeyFrame*> scaled_culled_keyframes;
    auto reference_it = references.begin();
    auto lost_it = lost.begin();
    for(auto pose_it = relative_frame_poses.begin();
        pose_it != relative_frame_poses.end() &&
        reference_it != references.end() && lost_it != lost.end();
        ++pose_it, ++reference_it, ++lost_it) {
        if(*lost_it)
            continue;

        KeyFrame* reference = *reference_it;
        std::vector<KeyFrame*> culled_chain;
        std::unordered_set<KeyFrame*> visited;
        while(reference && reference->isBad()) {
            if(!visited.insert(reference).second) {
                reference = nullptr;
                break;
            }
            culled_chain.push_back(reference);
            reference = reference->GetParent();
        }
        // Validate the whole chain before mutating any offset. Cyclic,
        // detached and foreign-map paths must not receive a partial update.
        if(!reference || reference->GetMap() != target_map)
            continue;

        pose_it->translation() *= scale;
        for(KeyFrame* culled : culled_chain) {
            if(scaled_culled_keyframes.insert(culled).second)
                culled->mTcp.translation() *= scale;
        }
    }
}

}  // namespace ORB_SLAM3
