#ifndef ORB_SLAM3_VISUAL_METRIC_IMU_RESET_H
#define ORB_SLAM3_VISUAL_METRIC_IMU_RESET_H

#include <vector>

namespace ORB_SLAM3 {
class Frame;
class KeyFrame;
namespace IMU { class Preintegrated; }

// Invalidate candidate inertial states without changing any visual pose or
// erasing measured IMU intervals. Caller serializes all supplied objects.
// Frame/preintegration pointers may alias; each allocation is processed once.
void ResetVisualMetricImuState(
    const std::vector<Frame*>& frames,
    const std::vector<KeyFrame*>& keyframes,
    IMU::Preintegrated* keyframe_accumulator);


}  // namespace ORB_SLAM3

#endif
