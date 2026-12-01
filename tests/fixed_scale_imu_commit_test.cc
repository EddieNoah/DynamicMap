#include "FixedScaleImuCommit.h"
#include "Frame.h"
#include "G2oTypes.h"
#include "KeyFrame.h"
#include "Map.h"

#include <cmath>
#include <iostream>
#include <memory>

using namespace ORB_SLAM3;
namespace {
bool Check(bool condition, const char* message) {
    if(!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}
Eigen::Matrix<float, 6, 1> Values(const IMU::Bias& bias) {
    Eigen::Matrix<float, 6, 1> result;
    result << bias.bax, bias.bay, bias.baz, bias.bwx, bias.bwy, bias.bwz;
    return result;
}
void PrepareFrame(Frame& frame, const IMU::Calib& calibration,
                  unsigned long id, double timestamp) {
    frame.mnId = id; frame.mTimeStamp = timestamp;
    frame.mbf = 0; frame.mb = 0; frame.mThDepth = 0; frame.N = 0;
    frame.mnScaleLevels = 1; frame.mfScaleFactor = 1; frame.mfLogScaleFactor = 0;
    frame.Nleft = -1; frame.Nright = -1;
    frame.mpCamera = nullptr; frame.mpCamera2 = nullptr;
    frame.mpORBvocabulary = nullptr; frame.mnDataset = 0;
    frame.mpLastKeyFrame = nullptr;
    frame.mK_.setIdentity(); frame.mImuCalib = calibration;
    frame.SetPose(Sophus::SE3f(Sophus::SO3f::exp(
        Eigen::Vector3f(0.1f, -0.2f, 0.15f)).matrix(),
        Eigen::Vector3f(2.0f + id, -1.0f, 0.7f)));
    frame.SetVelocity(Eigen::Vector3f(3, -2, 1));
    frame.SetNewBias(IMU::Bias(.01f, .02f, .03f, .001f, .002f, .003f));
}
void Integrate(IMU::Preintegrated& integration, int count) {
    for(int i = 0; i < count; ++i)
        integration.IntegrateNewMeasurement(
            Eigen::Vector3f(.3f, -.1f + .001f*i, 9.5f),
            Eigen::Vector3f(.02f, -.01f, .03f), .005f);
}
bool ApplyLocked(const FixedScaleImuInitializer::Result& result,
                 const FixedScaleImuCommit::Context& context,
                 std::string* error) {
    std::lock_guard<std::mutex> lock(result.map->mMutexMapUpdate);
    return FixedScaleImuCommit::Apply(result, context, error);
}
} // namespace

int main() {
    bool ok = true;
    Map map(0);
    IMU::Calib calibration(Sophus::SE3f(Sophus::SO3f::exp(
        Eigen::Vector3f(.03f, -.06f, .01f)).matrix(),
        Eigen::Vector3f(.05f, -.02f, .01f)), .01f, .1f, .001f, .01f);
    IMU::Preintegrated keyframeInterval(IMU::Bias(), calibration);
    IMU::Preintegrated lastInterval(IMU::Bias(), calibration);
    IMU::Preintegrated currentInterval(IMU::Bias(), calibration);
    IMU::Preintegrated oldInitialInterval(IMU::Bias(), calibration);
    Integrate(keyframeInterval, 40); // 0.2 s, with real raw samples
    Integrate(lastInterval, 30);    // 0.15 s
    Integrate(currentInterval, 30);
    Integrate(oldInitialInterval, 20);
    Frame origin, newest, last, current, initial;
    // An optional initial-frame snapshot has no solved anchor. Its private
    // historical interval must remain owned by that old segment.
    initial.mpImuPreintegrated = &oldInitialInterval;
    PrepareFrame(origin, calibration, 0, 0.0);
    PrepareFrame(newest, calibration, 1, .2);
    newest.mpImuPreintegrated = &keyframeInterval;
    KeyFrame first(origin, &map, nullptr), second(newest, &map, nullptr);
    first.mPrevKF = nullptr; second.mPrevKF = &first; first.mNextKF = &second;
    first.SetVelocity(Eigen::Vector3f(3,-2,1));
    second.SetVelocity(Eigen::Vector3f(3,-2,1));
    map.AddKeyFrame(&first); map.AddKeyFrame(&second);
    PrepareFrame(last, calibration, 10, .15);
    PrepareFrame(current, calibration, 11, .35);
    last.mpLastKeyFrame = &first; current.mpLastKeyFrame = &second;
    last.mpImuPreintegrated = &lastInterval;
    last.mpImuPreintegratedFrame = &lastInterval; // shared allocation
    current.mpImuPreintegrated = &currentInterval;
    current.mpImuPreintegratedFrame = &currentInterval;
    current.mpPrevFrame = &last;
    ConstraintPoseImu* shared = new ConstraintPoseImu(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Matrix15d::Identity());
    last.mpcpi = current.mpcpi = initial.mpcpi = shared;

    FixedScaleImuInitializer::Result candidate;
    candidate.map = &map; candidate.map_id = map.GetId();
    candidate.coordinate_revision = map.GetCoordinateRevisionEpoch();
    candidate.gravity_map = Sophus::SO3d::exp(
        Eigen::Vector3d(.31, -.21, .08)).matrix() *
        Eigen::Vector3d(0,0,-IMU::GRAVITY_VALUE);
    candidate.gyro_bias = Eigen::Vector3d(.007, -.006, .004);
    candidate.acc_bias = Eigen::Vector3d(.08, -.06, .04);
    const IMU::Bias solvedBias(.08f, -.06f, .04f, .007f, -.006f, .004f);
    FixedScaleImuInitializer::State firstState, secondState;
    firstState.keyframe = &first; firstState.keyframe_id = first.mnId;
    firstState.velocity_map = Eigen::Vector3d(.4,-.2,.1); firstState.bias = solvedBias;
    secondState.keyframe = &second; secondState.keyframe_id = second.mnId;
    secondState.velocity_map = Eigen::Vector3d(.6,.3,-.1); secondState.bias = solvedBias;
    candidate.states = {firstState, secondState};
    FixedScaleImuCommit::Context context;
    context.current = &current; context.last = &last;
    context.frames = {&initial, &last, &current, &last}; // frame aliases
    context.keyframe_accumulator = &currentInterval;
    context.accumulator_anchor = &second;

    const Eigen::Vector3f oldGravity = map.GetGravity();
    const auto revision = map.GetCoordinateRevisionEpoch();
    const Sophus::SE3f firstPose = first.GetPose(), secondPose = second.GetPose();
    const Sophus::SE3f lastPose = last.GetPose(), currentPose = current.GetPose();
    const IMU::Bias oldKfBias = second.GetImuBias(), oldFrameBias = current.mImuBias;
    const IMU::Bias oldIntegrationBias = currentInterval.GetOriginalBias();
    const Eigen::Vector3f oldDeltaVelocity = currentInterval.dV;
    const float oldDuration = currentInterval.dT;
    const Eigen::Vector3f oldInitialDelta = oldInitialInterval.dV;
    const IMU::Bias oldInitialBias = oldInitialInterval.GetOriginalBias();
    const auto preserved = [&]() {
        return !map.isImuInitialized() && !map.GetIniertialBA1() && !map.GetIniertialBA2() &&
            map.GetCoordinateRevisionEpoch() == revision &&
            (map.GetGravity()-oldGravity).norm() < 1e-6f &&
            (first.GetVelocity()-Eigen::Vector3f(3,-2,1)).norm() < 1e-6f &&
            (second.GetVelocity()-Eigen::Vector3f(3,-2,1)).norm() < 1e-6f &&
            (current.GetVelocity()-Eigen::Vector3f(3,-2,1)).norm() < 1e-6f &&
            (last.GetVelocity()-Eigen::Vector3f(3,-2,1)).norm() < 1e-6f &&
            (Values(second.GetImuBias())-Values(oldKfBias)).norm() < 1e-6f &&
            (Values(current.mImuBias)-Values(oldFrameBias)).norm() < 1e-6f &&
            (Values(currentInterval.GetOriginalBias())-Values(oldIntegrationBias)).norm() < 1e-6f &&
            (currentInterval.dV-oldDeltaVelocity).norm() < 1e-6f &&
            currentInterval.dT == oldDuration && current.mpcpi == shared &&
            last.mpcpi == shared && initial.mpcpi == shared && !first.bImu && !second.bImu;
    };
    std::string error;
    auto stale = candidate;
    ++stale.coordinate_revision;
    ok &= Check(!ApplyLocked(stale, context, &error) && preserved(),
                "stale map revision fails without any live write");
    auto invalid = candidate;
    ++invalid.states.back().keyframe_id;
    ok &= Check(!ApplyLocked(invalid, context, &error) && preserved(),
                "stale keyframe identity fails without partial gravity or velocity commit");
    invalid = candidate;
    invalid.states.erase(invalid.states.begin());
    ok &= Check(!ApplyLocked(invalid, context, &error) &&
                error.find("frame anchor pending") != std::string::npos && preserved(),
                "unsolved active frame anchor fails without live changes");
    IMU::Preintegrated missingRaw(IMU::Bias(), calibration);
    missingRaw.dT = oldDuration; missingRaw.C.setIdentity();
    current.mpImuPreintegratedFrame = &missingRaw;
    ok &= Check(!ApplyLocked(candidate, context, &error) &&
                error.find("raw IMU interval") != std::string::npos && preserved(),
                "fabricated preintegration summary cannot replace real raw samples");
    current.mpImuPreintegratedFrame = &currentInterval;
    current.mTimeStamp = .36;
    ok &= Check(!ApplyLocked(candidate, context, &error) && preserved(),
                "incorrect anchor-to-frame duration fails without mutation");
    current.mTimeStamp = .35;

    IMU::Preintegrated expectedCurrent(&currentInterval), expectedLast(&lastInterval);
    expectedCurrent.SetNewBias(solvedBias); expectedCurrent.Reintegrate();
    expectedLast.SetNewBias(solvedBias); expectedLast.Reintegrate();
    const Eigen::Vector3d expectedCurrentVelocity = secondState.velocity_map +
        candidate.gravity_map*.15 + second.GetImuRotation().cast<double>() *
        expectedCurrent.GetUpdatedDeltaVelocity().cast<double>();
    const Eigen::Vector3d expectedLastVelocity = firstState.velocity_map +
        candidate.gravity_map*.15 + first.GetImuRotation().cast<double>() *
        expectedLast.GetUpdatedDeltaVelocity().cast<double>();
    ok &= Check(ApplyLocked(candidate, context, &error),
                "valid candidate and exact active-frame intervals commit");
    if(!map.isImuInitialized()) {
        std::cerr << "commit error=" << error << '\n';
        delete shared;
        current.mpcpi = last.mpcpi = initial.mpcpi = nullptr;
    } else {
        ok &= Check(map.GetCoordinateRevisionEpoch() == revision &&
                    !map.GetIniertialBA1() && !map.GetIniertialBA2() &&
                    (map.GetGravity()-candidate.gravity_map.cast<float>()).norm() < 2e-6f,
                    "commit initializes IMU without claiming BA1/BA2 or replacing visual world");
        ok &= Check(current.HasVelocity() && last.HasVelocity() &&
                    (current.GetVelocity().cast<double>()-expectedCurrentVelocity).norm() < 2e-6 &&
                    (last.GetVelocity().cast<double>()-expectedLastVelocity).norm() < 2e-6,
                    "active frame velocities use tilted gravity, solved velocity and exact raw delta");
        ok &= Check((first.GetPose().matrix()-firstPose.matrix()).norm() < 1e-7 &&
                    (second.GetPose().matrix()-secondPose.matrix()).norm() < 1e-7 &&
                    (current.GetPose().matrix()-currentPose.matrix()).norm() < 1e-7 &&
                    (last.GetPose().matrix()-lastPose.matrix()).norm() < 1e-7,
                    "all keyframe and frame visual poses remain exactly fixed");
        ok &= Check(!current.mpcpi && !last.mpcpi && !initial.mpcpi &&
                    current.mpLastKeyFrame == &second && last.mpLastKeyFrame == &first &&
                    (Values(current.mImuBias)-Values(solvedBias)).norm() < 1e-6f &&
                    first.bImu && second.bImu,
                    "shared constraints are invalidated once and keyframe anchors are retained");
        ok &= Check((oldInitialInterval.dV-oldInitialDelta).norm() < 1e-7f &&
                    (Values(oldInitialInterval.GetUpdatedBias())-Values(oldInitialBias)).norm() < 1e-7f,
                    "unsolved initial-frame history is not rewritten through an optional alias");
        // A second reintegration can only retain duration/deltas if the commit
        // preserved the real raw sample list, not merely the summary fields.
        currentInterval.Reintegrate(); lastInterval.Reintegrate(); keyframeInterval.Reintegrate();
        ok &= Check(currentInterval.dT == oldDuration &&
                    std::abs(keyframeInterval.dT-.2f) < 1e-6f &&
                    (currentInterval.dV-expectedCurrent.dV).norm() < 1e-7f &&
                    (lastInterval.dV-expectedLast.dV).norm() < 1e-7f,
                    "aliased preintegrations retain raw IMU intervals after commit");
    }
    map.EraseKeyFrame(&first); map.EraseKeyFrame(&second);
    std::cout << (ok ? "fixed_scale_imu_commit_test PASS\n" : "fixed_scale_imu_commit_test FAIL\n");
    return ok ? 0 : 1;
}
