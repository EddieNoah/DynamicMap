#ifndef DYNAMIC_MAP_LOCALIZATION_RECOVERY_POLICY_H
#define DYNAMIC_MAP_LOCALIZATION_RECOVERY_POLICY_H

#include <cmath>

namespace ORB_SLAM3 {

inline bool BeginLocalizationRecoveryLoss(int previousState, int state,
                                           bool trackingSucceeded) {
    return previousState == 2 && !trackingSucceeded && (state == 3 || state == 4);
}

// Temporal matches still pass the normal geometric verifier. A failed
// temporal solve forces retrieval at the call site, regardless of this clock.
inline bool ScheduleGlobalRetrieval(int frame, int previousFrame, int interval,
                                    bool newKeyframe, int trackingState,
                                    int previousRetrievalState,
                                    bool legacyEveryUntrackedFrame) {
    return previousFrame < 0 || newKeyframe ||
           frame - previousFrame >= interval ||
           trackingState != previousRetrievalState ||
           (legacyEveryUntrackedFrame && trackingState != 2);
}

// A failed, non-metric local map must not suppress initialization forever.
// Metric maps and externally installed worlds retain their recovery policy.
inline bool RestartStalledPreImuMap(bool keepLocal, bool monocularImu,
                                   bool imuInitialized, bool externalWorld,
                                   bool trackingSucceeded, int trackingState,
                                   double timestamp, double lostTimestamp,
                                   double timeoutSeconds) {
    return keepLocal && monocularImu && !imuInitialized && !externalWorld &&
           !trackingSucceeded && (trackingState == 3 || trackingState == 4) &&
           std::isfinite(timestamp) && std::isfinite(lostTimestamp) &&
           lostTimestamp >= 0.0 && std::isfinite(timeoutSeconds) &&
           timeoutSeconds > 0.0 && timestamp - lostTimestamp > timeoutSeconds;
}

}  // namespace ORB_SLAM3
#endif
