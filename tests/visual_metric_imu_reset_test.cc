#include "VisualMetricImuReset.h"
#include "System.h"
#include "G2oTypes.h"
#include "KeyFrame.h"
#include "Map.h"

#include <cmath>
#include <iostream>
#include <limits>

using namespace ORB_SLAM3;

namespace ORB_SLAM3 {
void DetachLiveFramesForNewMap(
    const std::vector<Frame*>& frames,
    const std::vector<KeyFrame*>& retained_keyframes,
    IMU::Preintegrated*& keyframe_accumulator);
}

namespace {

bool Check(bool condition, const char* message) {
    if(!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

bool Neutral(const IMU::Bias& bias) {
    return bias.bax == 0.0f && bias.bay == 0.0f && bias.baz == 0.0f &&
           bias.bwx == 0.0f && bias.bwy == 0.0f && bias.bwz == 0.0f;
}

bool CheckNewMapDetachment(const IMU::Calib& calibration,
                            const IMU::Bias& bias,
                            const Sophus::SE3f& pose) {
    bool passed = true;
    Map archived(0);
    KeyFrame retained;
    retained.mnId = 600;
    retained.UpdateMap(&archived);
    retained.mImuCalib = calibration;
    retained.SetPose(pose);
    retained.SetVelocity(Eigen::Vector3f(1.5f, -.7f, .2f));
    IMU::Preintegrated* retainedInterval = new IMU::Preintegrated(bias, calibration);
    for(int i = 0; i < 20; ++i)
        retainedInterval->IntegrateNewMeasurement(
            Eigen::Vector3f(.1f*i, -.3f, 9.7f),
            Eigen::Vector3f(.05f, -.02f, .1f), .01f);
    retained.mpImuPreintegrated = retainedInterval;
    retained.SetNewBias(bias);
    retained.bImu = true;
    archived.AddKeyFrame(&retained);
    archived.MarkExternalWorldInstalled();
    archived.SetImuInitialized(); archived.SetIniertialBA1(); archived.SetIniertialBA2();
    const auto revision = archived.GetCoordinateRevisionEpoch();
    const float duration = retainedInterval->dT;
    const Eigen::Vector3f deltaVelocity = retainedInterval->dV;
    Frame current, previous, initial, indirect;
    for(Frame* frame : {&current, &previous, &initial, &indirect}) {
        frame->SetPose(pose);
        frame->SetVelocity(Eigen::Vector3f(3, 2, 1));
        frame->mpLastKeyFrame = &retained;
        frame->mpReferenceKF = &retained;
        frame->mpImuPreintegrated = retainedInterval;
        frame->mpImuPreintegratedFrame = retainedInterval;
    }
    current.mpPrevFrame = &previous;
    previous.mpPrevFrame = &indirect;
    indirect.mpPrevFrame = &current; // cyclic shallow alias graph
    current.mpcpi = new ConstraintPoseImu(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Matrix15d::Identity());
    previous.mpcpi = initial.mpcpi = indirect.mpcpi = current.mpcpi;
    IMU::Preintegrated* trackerAccumulator = retainedInterval;
    DetachLiveFramesForNewMap({&current, &previous, &initial, &current, nullptr},
                              {&retained, &retained}, trackerAccumulator);
    for(Frame* frame : {&current, &previous, &initial, &indirect})
        passed &= Check(!frame->isSet() && !frame->HasVelocity() && !frame->mpcpi &&
                        !frame->mpImuPreintegrated && !frame->mpImuPreintegratedFrame &&
                        !frame->mpPrevFrame && !frame->mpLastKeyFrame && !frame->mpReferenceKF,
                        "New map detaches every live/initial/indirect Frame alias once");
    passed &= Check(!trackerAccumulator && retained.mpImuPreintegrated == retainedInterval &&
                    retainedInterval->dT == duration &&
                    (retainedInterval->dV-deltaVelocity).norm() < 1e-7f &&
                    (retained.GetPose().matrix()-pose.matrix()).norm() < 1e-7f &&
                    (retained.GetVelocity()-Eigen::Vector3f(1.5f,-.7f,.2f)).norm() < 1e-7f &&
                    retained.bImu && retained.GetImuBias().bax == bias.bax &&
                    archived.isImuInitialized() && archived.GetIniertialBA1() &&
                    archived.GetIniertialBA2() && archived.IsExternalWorldInstalled() &&
                    archived.KeyFramesInMap() == 1 &&
                    archived.GetCoordinateRevisionEpoch() == revision,
                    "New map startup retains archived Map/KF pose, inertial state and owned raw interval");
    retainedInterval->Reintegrate();
    passed &= Check(retainedInterval->dT == duration &&
                    (retainedInterval->dV-deltaVelocity).norm() < 1e-7f,
                    "Retained keyframe still owns its complete raw IMU history");

    // The real failure was an old initial-frame pointer surviving release of
    // a tracker-only accumulator. Detach without ever reading through it, then
    // exercise the next visual-world initialization's reset on fresh state.
    IMU::Preintegrated* trackerOnly = new IMU::Preintegrated(bias, calibration);
    trackerOnly->IntegrateNewMeasurement(Eigen::Vector3f(0,0,9.7f),
                                         Eigen::Vector3f::Zero(), .01f);
    current.mpImuPreintegrated = previous.mpImuPreintegrated =
        initial.mpImuPreintegrated = trackerOnly;
    current.mpImuPreintegratedFrame = initial.mpImuPreintegratedFrame = trackerOnly;
    DetachLiveFramesForNewMap({&current, &previous, &initial}, {}, trackerOnly);
    passed &= Check(!trackerOnly && !initial.mpImuPreintegrated &&
                    !initial.mpImuPreintegratedFrame,
                    "Tracker-only accumulator is retired after initial-frame aliases are detached");
    IMU::Preintegrated fresh(IMU::Bias(), calibration);
    ResetVisualMetricImuState({&current, &previous, &initial}, {}, &fresh);
    passed &= Check(fresh.dT == 0.0f && retainedInterval->dT == duration &&
                    retained.GetImuBias().bax == bias.bax &&
                    (retained.GetVelocity()-Eigen::Vector3f(1.5f,-.7f,.2f)).norm() < 1e-7f,
                    "Next visual-world reset is safe and does not rewrite the archived segment");
    DetachLiveFramesForNewMap({&current, &previous, &initial}, {}, trackerOnly);
    archived.EraseKeyFrame(&retained);
    retained.mpImuPreintegrated = nullptr;
    delete retainedInterval;
    return passed;
}

}  // namespace

int main() {
    bool passed = true;
    Map map;
    const auto anyId = std::numeric_limits<unsigned long>::max();
    const auto anyRevision = std::numeric_limits<uint64_t>::max();
    const Sophus::SE3f tilted(
        Sophus::SO3f::exp(Eigen::Vector3f(0.3f, -0.2f, 0.1f)),
        Eigen::Vector3f(2.0f, -1.0f, 0.5f));
    const Sophus::SE3f yaw(
        Sophus::SO3f::exp(Eigen::Vector3f(0.0f, 0.0f, 0.3f)),
        Eigen::Vector3f(2.0f, -1.0f, 0.5f));
    const auto valid = [&](const Sophus::SE3f& transform, float scale,
                            bool inertial, bool reset, const Map* expected,
                            unsigned long id, uint64_t revision) {
        return System::IsGlobalMapTransformRequestValid(
            transform, scale, inertial, reset, expected, id, revision);
    };
    passed &= Check(!valid(tilted, 2.0f, true, false, &map, map.GetId(), 0),
                    "Ordinary IMU handoff still rejects scale and tilt");
    passed &= Check(valid(yaw, 1.0f, true, false, nullptr, anyId, anyRevision),
                    "Ordinary unit-scale yaw handoff remains available");
    passed &= Check(valid(tilted, 2.0f, true, true, &map, map.GetId(), 0),
                    "Explicit exactly bound visual metric handoff accepts scale and tilt");
    passed &= Check(!valid(tilted, 2.0f, true, true, nullptr, map.GetId(), 0) &&
                    !valid(tilted, 2.0f, true, true, &map, anyId, 0) &&
                    !valid(tilted, 2.0f, true, true, &map, map.GetId(), anyRevision),
                    "Resetting inertial state cannot use wildcard bindings");
    passed &= Check(!valid(tilted, 2.0f, false, true, &map, map.GetId(), 0) &&
                    valid(tilted, 2.0f, false, false, nullptr, anyId, anyRevision),
                    "Explicit IMU reset requires IMU sensor; ordinary visual similarity is valid");
    passed &= Check(!valid(yaw, 0.0f, true, true, &map, map.GetId(), 0) &&
                    !valid(yaw, std::numeric_limits<float>::quiet_NaN(),
                           true, true, &map, map.GetId(), 0),
                    "Explicit reset cannot bypass malformed-scale rejection");

    const IMU::Calib calibration(Sophus::SE3f(),
                                 0.01f, 0.1f, 0.001f, 0.01f);
    const IMU::Bias staleBias(0.1f, -0.2f, 0.05f, 0.01f, -0.02f, 0.03f);
    IMU::Preintegrated accumulated(staleBias, calibration);
    IMU::Preintegrated frameInterval(staleBias, calibration);
    IMU::Preintegrated expected(IMU::Bias(), calibration);
    for(int i = 0; i < 20; ++i) {
        const Eigen::Vector3f acceleration(0.1f * i, -0.3f, 9.7f);
        const Eigen::Vector3f angularVelocity(0.05f, -0.02f, 0.1f);
        accumulated.IntegrateNewMeasurement(acceleration, angularVelocity, 0.01f);
        frameInterval.IntegrateNewMeasurement(acceleration, angularVelocity, 0.01f);
        expected.IntegrateNewMeasurement(acceleration, angularVelocity, 0.01f);
    }
    const float originalDuration = accumulated.dT;
    Frame current, previous;
    current.SetPose(tilted);
    previous.SetPose(yaw);
    current.SetVelocity(Eigen::Vector3f(3.0f, 2.0f, 1.0f));
    previous.SetVelocity(Eigen::Vector3f(-2.0f, 0.4f, 0.5f));
    current.mImuBias = previous.mImuBias = staleBias;
    current.mPredBias = previous.mPredBias = staleBias;
    current.mpImuPreintegrated = previous.mpImuPreintegrated = &accumulated;
    current.mpImuPreintegratedFrame = previous.mpImuPreintegratedFrame = &frameInterval;
    current.mpcpi = new ConstraintPoseImu(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Matrix15d::Identity());
    previous.mpcpi = current.mpcpi;
    KeyFrame keyframe;
    keyframe.mImuCalib = calibration;
    keyframe.SetPose(yaw);
    keyframe.SetVelocity(Eigen::Vector3f(5.0f, 4.0f, 3.0f));
    keyframe.mpImuPreintegrated = &accumulated;
    keyframe.SetNewBias(staleBias);
    keyframe.bImu = true;
    map.MarkExternalWorldInstalled();
    map.SetImuInitialized();
    map.SetIniertialBA1();
    map.SetIniertialBA2();

    map.ResetInertialInitialization();
    ResetVisualMetricImuState(
        {&current, &previous, &current, nullptr}, {&keyframe, &keyframe}, &accumulated);
    passed &= Check(!map.isImuInitialized() && !map.GetIniertialBA1() &&
                    !map.GetIniertialBA2() && map.IsExternalWorldInstalled(),
                    "Visual metric world is retained without fake IMU/BA readiness");
    passed &= Check((current.GetPose().matrix() - tilted.matrix()).norm() < 1e-7f &&
                    (previous.GetPose().matrix() - yaw.matrix()).norm() < 1e-7f &&
                    (keyframe.GetPose().matrix() - yaw.matrix()).norm() < 1e-7f,
                    "Inertial reset does not degrade camera poses");
    passed &= Check(!current.HasVelocity() && !previous.HasVelocity() &&
                    !keyframe.isVelocitySet() && !keyframe.bImu &&
                    current.mpcpi == nullptr && previous.mpcpi == nullptr,
                    "Stale velocity validity and all aliased marginalized priors are cleared");
    passed &= Check(Neutral(current.mImuBias) && Neutral(previous.mImuBias) &&
                    Neutral(current.mPredBias) && Neutral(keyframe.GetImuBias()) &&
                    Neutral(accumulated.GetOriginalBias()) &&
                    Neutral(frameInterval.GetOriginalBias()),
                    "Live states and preintegrations use consistent candidate bias");
    passed &= Check(std::abs(accumulated.dT - originalDuration) < 1e-7f &&
                    std::abs(frameInterval.dT - originalDuration) < 1e-7f &&
                    (accumulated.dR - expected.dR).norm() < 1e-6f &&
                    (accumulated.dP - expected.dP).norm() < 1e-6f &&
                    (accumulated.dV - expected.dV).norm() < 1e-6f &&
                    (frameInterval.dV - expected.dV).norm() < 1e-6f,
                    "Raw measurements and time intervals survive unbiased reintegration");
    // Repeat must remain safe with the same aliasing and an already-cleared
    // prior; no new samples or duplicate interval are manufactured.
    ResetVisualMetricImuState({&current, &previous}, {&keyframe}, &accumulated);
    passed &= Check(std::abs(accumulated.dT - originalDuration) < 1e-7f &&
                    (accumulated.dV - expected.dV).norm() < 1e-6f,
                    "Repeated reset remains measurement-preserving");
    passed &= CheckNewMapDetachment(calibration, staleBias, yaw);
    if(passed) std::cout << "Visual metric IMU reset tests passed\n";
    return passed ? 0 : 1;
}
