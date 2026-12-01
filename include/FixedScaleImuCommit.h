#ifndef ORB_SLAM3_FIXED_SCALE_IMU_COMMIT_H
#define ORB_SLAM3_FIXED_SCALE_IMU_COMMIT_H

#include "FixedScaleImuInitializer.h"

namespace ORB_SLAM3 {
class Frame;

// Commits candidate-only inertial states without changing visual geometry.
// The caller holds candidate.map->mMutexMapUpdate continuously from Solve
// through Apply, verifies that the Atlas still owns that active map, and runs
// at a tracking frame boundary (no concurrent Frame construction/preintegration).
class FixedScaleImuCommit {
public:
    struct Context {
        Frame* current = nullptr;
        Frame* last = nullptr;
        // Includes shallow Frame aliases so shared constraints can be removed
        // before their allocation is deleted once. Current/last are automatic.
        std::vector<Frame*> frames;
        IMU::Preintegrated* keyframe_accumulator = nullptr;
        KeyFrame* accumulator_anchor = nullptr;
    };
    static bool Apply(const FixedScaleImuInitializer::Result& candidate,
                      const Context& context, std::string* error = nullptr);
};
} // namespace ORB_SLAM3
#endif
