#include "LocalizationRecoveryPolicy.h"
#include <iostream>
#include <limits>

int main() {
    using namespace ORB_SLAM3;
    bool ok = true;
    const auto check = [&](bool result, const char* description) {
        if(!result) std::cerr << "FAIL " << description << '\n';
        ok &= result;
    };
    check(BeginLocalizationRecoveryLoss(2,4,false),
          "small-map direct LOST transition starts the loss clock");
    check(BeginLocalizationRecoveryLoss(2,3,false),
          "local-map RECENTLY_LOST transition starts the loss clock");
    check(!BeginLocalizationRecoveryLoss(3,3,false) &&
          !BeginLocalizationRecoveryLoss(3,4,false),
          "continued outage retains its original loss clock");
    check(!BeginLocalizationRecoveryLoss(2,3,true),
          "successful recovery cannot start an outage");
    check(RestartStalledPreImuMap(true,true,false,false,false,3,10.,6.7,3.),
          "stalled pre-metric visual map restarts");
    check(!RestartStalledPreImuMap(true,true,false,false,false,3,9.7,6.7,3.),
          "short visual loss keeps its map");
    check(!RestartStalledPreImuMap(true,true,true,false,false,3,100.,6.7,3.),
          "initialized metric map is retained");
    check(!RestartStalledPreImuMap(true,true,false,true,false,3,100.,6.7,3.),
          "external world is retained");
    check(!RestartStalledPreImuMap(true,true,false,false,true,2,100.,6.7,3.),
          "successful recovery is retained");
    check(!RestartStalledPreImuMap(true,true,false,false,false,1,100.,6.7,3.),
          "two-view initialization does not time out as lost");
    check(!RestartStalledPreImuMap(true,true,false,false,false,3,100.,6.7,0.),
          "zero timeout explicitly restores legacy recovery");
    check(!RestartStalledPreImuMap(true,true,false,false,false,3,
          std::numeric_limits<double>::quiet_NaN(),6.7,3.), "invalid time is rejected");
    check(!ScheduleGlobalRetrieval(12,10,5,false,1,1,false),
          "stable uninitialized state respects retrieval interval");
    check(ScheduleGlobalRetrieval(15,10,5,false,1,1,false), "periodic retrieval");
    check(ScheduleGlobalRetrieval(12,10,5,false,3,2,false), "loss triggers retrieval");
    check(ScheduleGlobalRetrieval(12,10,5,true,2,2,false), "new keyframe triggers retrieval");
    check(ScheduleGlobalRetrieval(12,10,5,false,1,1,true), "legacy policy is selectable");
    check(ScheduleGlobalRetrieval(3,-1,5,false,1,-1,false), "first frame retrieves");
    return ok ? 0 : 1;
}
