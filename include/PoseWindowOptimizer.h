#ifndef ORB_SLAM3_POSE_WINDOW_OPTIMIZER_H
#define ORB_SLAM3_POSE_WINDOW_OPTIMIZER_H

#include <sophus/se3.hpp>
#include <cstddef>
#include <deque>

namespace ORB_SLAM3 {

struct PoseWindowConfig {
    std::size_t window_size = 5;
    int iterations = 4;
    float relative_weight = 0.25f;
    float huber_delta = 2.5f;
};

class PoseWindowOptimizer {
public:
    explicit PoseWindowOptimizer(PoseWindowConfig config = PoseWindowConfig());
    void Reset();
    bool Add(int frameIndex, const Sophus::SE3f& absoluteCameraFromMap,
             const Sophus::SE3f& relativeCameraMotion, bool hasRelativeMotion,
             Sophus::SE3f* optimizedCameraFromMap);

private:
    struct Sample {
        int frame_index = -1;
        Sophus::SE3d absolute;
        Sophus::SE3d estimate;
        Sophus::SE3d relative_from_previous;
        bool has_relative = false;
    };
    PoseWindowConfig mConfig;
    std::deque<Sample, Eigen::aligned_allocator<Sample>> mSamples;
};

}  // namespace ORB_SLAM3
#endif
