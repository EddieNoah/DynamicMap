#include "FixedScaleImuCommit.h"

#include "Frame.h"
#include "G2oTypes.h"
#include "KeyFrame.h"
#include "Map.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <set>

namespace ORB_SLAM3 {
namespace {
Eigen::Matrix<float, 6, 1> BiasVector(const IMU::Bias& bias) {
    Eigen::Matrix<float, 6, 1> values;
    values << bias.bax, bias.bay, bias.baz,
              bias.bwx, bias.bwy, bias.bwz;
    return values;
}
bool SameDuration(double actual, double expected) {
    return std::isfinite(actual) && std::isfinite(expected) &&
           actual >= 0.0 && expected >= 0.0 &&
           std::abs(actual-expected) <= std::max(1e-4, 5e-4*expected);
}
bool FiniteIntegration(const IMU::Preintegrated& integration) {
    return std::isfinite(integration.dT) && integration.dT >= 0.0f &&
           integration.C.allFinite() && integration.Info.allFinite() &&
           integration.dR.allFinite() && integration.dV.allFinite() &&
           integration.dP.allFinite() && integration.JRg.allFinite() &&
           integration.JVg.allFinite() && integration.JVa.allFinite() &&
           integration.JPg.allFinite() && integration.JPa.allFinite() &&
           integration.avgA.allFinite() && integration.avgW.allFinite() &&
           BiasVector(integration.b).allFinite();
}
} // namespace

bool FixedScaleImuCommit::Apply(
    const FixedScaleImuInitializer::Result& candidate,
    const Context& context, std::string* error) {
    const auto reject = [&](const std::string& reason) {
        if(error) *error = reason;
        return false;
    };
    Map* map = candidate.map;
    if(!map || map->IsBad() || map->GetId() != candidate.map_id ||
       map->GetCoordinateRevisionEpoch() != candidate.coordinate_revision)
        return reject("fixed-scale candidate map generation changed");
    if(candidate.states.empty() || !candidate.gravity_map.allFinite() ||
       std::abs(candidate.gravity_map.norm()-IMU::GRAVITY_VALUE) > 1e-3 ||
       !candidate.gyro_bias.allFinite() || !candidate.acc_bias.allFinite() ||
       !candidate.gyro_bias.cast<float>().allFinite() ||
       !candidate.acc_bias.cast<float>().allFinite())
        return reject("invalid fixed-scale inertial candidate");
    const IMU::Bias bias(candidate.acc_bias.x(), candidate.acc_bias.y(),
                         candidate.acc_bias.z(), candidate.gyro_bias.x(),
                         candidate.gyro_bias.y(), candidate.gyro_bias.z());

    using State = FixedScaleImuInitializer::State;
    std::map<KeyFrame*, const State*> states;
    std::set<unsigned long> keyframeIds;
    const auto liveKeyframes = map->GetAllKeyFrames();
    const std::set<KeyFrame*> membership(liveKeyframes.begin(), liveKeyframes.end());
    std::set<IMU::Preintegrated*> integrations;
    for(const State& state : candidate.states) {
        KeyFrame* keyframe = state.keyframe;
        // Check membership before dereferencing a candidate's potentially
        // stale pointer. Bad/foreign/duplicate frames never receive a write.
        if(!keyframe || !membership.count(keyframe) || keyframe->isBad() ||
           keyframe->GetMap() != map || keyframe->mnId != state.keyframe_id ||
           !states.emplace(keyframe, &state).second ||
           !keyframeIds.insert(state.keyframe_id).second ||
           !state.velocity_map.allFinite() ||
           !state.velocity_map.cast<float>().allFinite() ||
           !BiasVector(state.bias).allFinite() ||
           (BiasVector(state.bias)-BiasVector(bias)).norm() > 1e-6f ||
           !std::isfinite(keyframe->mTimeStamp) ||
           !keyframe->GetPose().matrix().allFinite())
            return reject("fixed-scale candidate keyframe state changed or is invalid");
        if(keyframe->mpImuPreintegrated)
            integrations.insert(keyframe->mpImuPreintegrated);
    }

    if(!context.current || !context.last || !context.current->isSet() ||
       !context.last->isSet())
        return reject("frame anchor pending: current/last visual frame unavailable");
    std::set<Frame*> frames(context.frames.begin(), context.frames.end());
    frames.erase(nullptr);
    frames.insert(context.current);
    frames.insert(context.last);
    std::set<ConstraintPoseImu*> constraints;
    for(Frame* frame : frames) {
        if(frame->mpcpi) constraints.insert(frame->mpcpi);
        // An old initial-frame snapshot may belong to a different local
        // segment. Remove its stale constraint alias, but do not change an
        // IMU interval owned by an unsolved/foreign keyframe through it.
        if(frame != context.current && frame != context.last &&
           (!frame->isSet() || !states.count(frame->mpLastKeyFrame)))
            continue;
        if(frame->mpImuPreintegrated)
            integrations.insert(frame->mpImuPreintegrated);
        if(frame->mpImuPreintegratedFrame)
            integrations.insert(frame->mpImuPreintegratedFrame);
    }
    if(context.keyframe_accumulator) {
        if(!context.accumulator_anchor || !states.count(context.accumulator_anchor))
            return reject("frame anchor pending: accumulator keyframe not solved");
        const double span = context.current->mTimeStamp -
                            context.accumulator_anchor->mTimeStamp;
        if(!SameDuration(context.keyframe_accumulator->dT, span))
            return reject("accumulator raw IMU interval does not match its solved anchor");
        integrations.insert(context.keyframe_accumulator);
    }

    // Reintegrate private copies first. Raw samples are retained by CopyFrom;
    // checking dT after reintegration rejects a fabricated summary without
    // its actual sample interval. Shared Frame/KF pointers are copied once.
    std::map<IMU::Preintegrated*, std::unique_ptr<IMU::Preintegrated>> staged;
    for(IMU::Preintegrated* integration : integrations) {
        if(!FiniteIntegration(*integration))
            return reject("nonfinite live preintegration before fixed-scale commit");
        std::unique_ptr<IMU::Preintegrated> copy(new IMU::Preintegrated(integration));
        copy->SetNewBias(bias);
        copy->Reintegrate();
        if(!FiniteIntegration(*copy) || !SameDuration(copy->dT, integration->dT))
            return reject("raw IMU interval missing or invalid after candidate reintegration");
        staged.emplace(integration, std::move(copy));
    }

    using FrameState = std::pair<Frame*, Eigen::Vector3f>;
    std::vector<FrameState, Eigen::aligned_allocator<FrameState>> frameStates;
    std::set<Frame*> velocityReady;
    for(Frame* frame : frames) {
        if(!frame->isSet()) continue;
        const bool required = frame == context.current || frame == context.last;
        const auto state = states.find(frame->mpLastKeyFrame);
        if(state == states.end()) {
            if(required)
                return reject("frame anchor pending: current/last keyframe not solved");
            continue;
        }
        KeyFrame* anchor = state->first;
        const double dt = frame->mTimeStamp - anchor->mTimeStamp;
        if(!std::isfinite(dt) || dt < -1e-6 ||
           !frame->GetPose().matrix().allFinite())
            return reject("invalid active frame timestamp or visual pose");
        Eigen::Vector3d velocity = state->second->velocity_map;
        if(frame->mnId == anchor->mnFrameId) {
            if(!SameDuration(std::max(0.0, dt), 0.0))
                return reject("keyframe/frame identity has inconsistent timestamp");
        } else {
            auto integration = staged.find(frame->mpImuPreintegrated);
            if(integration == staged.end() || dt <= 0.0 ||
               !SameDuration(integration->second->dT, dt))
                return reject("frame anchor pending: exact keyframe-to-frame IMU interval unavailable");
            const Eigen::Matrix3d rotation = anchor->GetImuRotation().cast<double>();
            if(!rotation.allFinite())
                return reject("invalid solved keyframe body rotation");
            velocity += candidate.gravity_map * dt + rotation *
                integration->second->GetUpdatedDeltaVelocity().cast<double>();
        }
        if(!velocity.allFinite() || !velocity.cast<float>().allFinite())
            return reject("nonfinite propagated frame velocity");
        frameStates.emplace_back(frame, velocity.cast<float>());
        velocityReady.insert(frame);
    }
    if(!velocityReady.count(context.current) || !velocityReady.count(context.last))
        return reject("frame anchor pending: required velocity not available");

    // All possible rejections precede live writes. Keep visual poses and the
    // map revision exactly as installed by the independent visual solution.
    if(!map->SetGravity(candidate.gravity_map.cast<float>()))
        return reject("candidate gravity cannot be stored in metric map");
    for(const State& state : candidate.states) {
        state.keyframe->SetVelocity(state.velocity_map.cast<float>());
        state.keyframe->SetNewBias(bias);
        state.keyframe->bImu = true;
    }
    for(Frame* frame : frames) {
        frame->mpcpi = nullptr;
        if(velocityReady.count(frame)) {
            frame->SetNewBias(bias);
            frame->mPredBias = bias;
        } else {
            frame->ClearVelocity();
        }
    }
    for(const FrameState& state : frameStates)
        state.first->SetVelocity(state.second);
    for(auto& integration : staged)
        integration.first->CopyFrom(integration.second.get());
    for(ConstraintPoseImu* constraint : constraints) delete constraint;
    // BA1/BA2 describe actual subsequent inertial BA, not an initialization.
    map->SetImuInitialized();
    if(error) error->clear();
    return true;
}
} // namespace ORB_SLAM3
