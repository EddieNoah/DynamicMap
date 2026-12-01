#include "MapVioBackend.h"
#include "CameraModels/Pinhole.h"
#include <Eigen/Geometry>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>

using namespace ORB_SLAM3;

namespace {
bool Check(bool value, const char* message) {
    if (!value) std::cerr << "FAIL: " << message << std::endl;
    return value;
}

MapVioBackend::Config Configuration(Pinhole* camera) {
    MapVioBackend::Config config;
    config.camera = camera;
    config.calibration = IMU::Calib(Sophus::SE3f(), 0.002f, 0.02f,
                                    0.0001f, 0.001f);
    config.window_size = 3;
    config.iterations = 4;
    config.minimum_anchor_inliers = 8;
    config.minimum_anchor_frame_gap = 1;
    config.minimum_anchor_translation_m = 0.0;
    config.minimum_anchor_rotation_rad = 0.0;
    return config;
}

MapVioBackend::FrameInput FirstFrame() {
    MapVioBackend::FrameInput input;
    input.metric_ready = true;
    input.initial_state.frame_id = 0;
    input.initial_state.timestamp = 0.0;
    input.initial_state.odom_from_body = Sophus::SE3d();
    input.initial_state.velocity_odom.setZero();
    input.initial_state.bias = IMU::Bias();
    return input;
}

MapVioBackend::FrameInput NextFrame(
    uint64_t frame_id, const IMU::Calib& calibration,
    float x_acceleration = 0.5f, float z_angular_velocity = 0.0f) {
    MapVioBackend::FrameInput input = FirstFrame();
    input.initial_state.frame_id = frame_id;
    input.initial_state.timestamp = 0.1 * static_cast<double>(frame_id);
    input.imu_from_previous.reset(new IMU::Preintegrated(IMU::Bias(), calibration));
    // The backend's VIO trajectory accelerates at 0.5 m/s^2. The independent
    // map anchors below follow a constant-velocity path, creating a controlled
    // relative drift while retaining a physically valid IMU interval.
    // Match a real 200-Hz IMU interval. One 0.1-s sample produces a rank-6
    // covariance for the 9-D rotation/velocity/position factor and cannot
    // support an undamped measurement marginal.
    for(int sample = 0; sample < 20; ++sample)
        input.imu_from_previous->IntegrateNewMeasurement(
            Eigen::Vector3f(x_acceleration, 0.f,
                            static_cast<float>(IMU::GRAVITY_VALUE)),
            Eigen::Vector3f(0.f, 0.f, z_angular_velocity), 0.005f);
    return input;
}

Eigen::Matrix<double, 6, 6> AdjointRotationTranslation(
    const Sophus::SE3d& transform) {
    Eigen::Matrix<double, 6, 6> adjoint =
        Eigen::Matrix<double, 6, 6>::Zero();
    const Eigen::Matrix3d rotation = transform.rotationMatrix();
    adjoint.topLeftCorner<3, 3>() = rotation;
    adjoint.bottomRightCorner<3, 3>() = rotation;
    adjoint.bottomLeftCorner<3, 3>() =
        Sophus::SO3d::hat(transform.translation()) * rotation;
    return adjoint;
}

MapVioBackend::MapAnchor MakeAnchor(
    uint64_t frame_id, const Sophus::SE3d& map_from_map,
    double x_override = std::numeric_limits<double>::quiet_NaN()) {
    const double x = std::isfinite(x_override)
        ? x_override : 0.1 * static_cast<double>(frame_id);
    Sophus::SE3d map_from_camera(
        Sophus::SO3d(), Eigen::Vector3d(x, 0.0, 0.0));
    map_from_camera = map_from_map * map_from_camera;

    MapVioBackend::MapAnchor anchor;
    anchor.camera_from_map = map_from_camera.inverse();
    anchor.covariance = Eigen::Matrix<double, 6, 6>::Identity() * 1e-20;
    // `map_from_map` is a left change of map coordinates. Transport the
    // right-tangent covariance with the same coordinate change so the relative
    // factor has identical uncertainty in either map frame.
    const Eigen::Matrix<double, 6, 6> adjoint =
        AdjointRotationTranslation(map_from_map);
    anchor.covariance = adjoint * anchor.covariance * adjoint.transpose();
    anchor.inliers = 32;
    anchor.reprojection_rmse_px = 0.45;
    return anchor;
}

bool ProcessSequence(
    MapVioBackend* backend, const MapVioBackend::Config& config,
    uint64_t last_frame, const std::set<uint64_t>& anchor_frames,
    const Sophus::SE3d& map_from_map,
    MapVioBackend::Result* result, std::string* error,
    int invalid_covariance_frame = -1,
    int high_innovation_frame = -1,
    float local_acceleration_x = 0.5f,
    float local_angular_velocity_z = 0.0f,
    double map_velocity_x = 0.1) {
    if (!backend || !result) return false;
    for (uint64_t frame_id = 0; frame_id <= last_frame; ++frame_id) {
        MapVioBackend::FrameInput input = frame_id == 0
            ? FirstFrame() : NextFrame(frame_id, config.calibration,
                                       local_acceleration_x,
                                       local_angular_velocity_z);
        if (anchor_frames.count(frame_id) != 0 ||
            static_cast<int>(frame_id) == invalid_covariance_frame ||
            static_cast<int>(frame_id) == high_innovation_frame) {
            input.has_map_anchor = true;
            input.map_anchor = MakeAnchor(
                frame_id, map_from_map,
                static_cast<int>(frame_id) == high_innovation_frame
                    ? 3.0 : map_velocity_x * static_cast<double>(frame_id));
            if (static_cast<int>(frame_id) == invalid_covariance_frame)
                input.map_anchor.covariance(0, 0) = -1.0;
        }
        if (!backend->Process(input, result, error)) return false;
    }
    return true;
}

double CameraCenterX(const MapVioBackend::State& state,
                     const IMU::Calib& calibration) {
    return (state.odom_from_body * calibration.mTbc.cast<double>())
        .translation().x();
}

MapVioBackend::LocalObservation ObserveLocalPoint(
    uint64_t frame_id, const Sophus::SE3d& body_from_odom,
    const Eigen::Vector3d& point, double inverse_variance = 1.0) {
    MapVioBackend::LocalObservation observation;
    observation.measurement_id = (frame_id << 32) | 77;
    observation.landmark_id = 77;
    observation.initial_point_odom = point;
    const Eigen::Vector3d camera_point = body_from_odom * point;
    observation.pixel = Eigen::Vector2d(
        300.0 * camera_point.x() / camera_point.z() + 320.0,
        300.0 * camera_point.y() / camera_point.z() + 240.0);
    observation.inverse_variance = inverse_variance;
    return observation;
}

bool SameLocalHistory(const MapVioBackend::Result& left,
                      const MapVioBackend::Result& right,
                      double tolerance) {
    if (left.history_states.size() != right.history_states.size()) return false;
    for (std::size_t i = 0; i < left.history_states.size(); ++i) {
        if (left.history_states[i].frame_id != right.history_states[i].frame_id ||
            (left.history_states[i].odom_from_body.matrix() -
             right.history_states[i].odom_from_body.matrix()).norm() > tolerance) {
            return false;
        }
    }
    return true;
}
}

int main() {
    Pinhole camera({300.f, 300.f, 320.f, 240.f});
    bool ok = true;
    std::string error;

    // Gravity is installed in the local odometry world and cannot be changed
    // after a segment starts.
    MapVioBackend gravityBackend{Configuration(&camera)};
    MapVioBackend::Result gravityResult;
    const Eigen::Vector3d tiltedGravity(0.0, -IMU::GRAVITY_VALUE, 0.0);
    ok &= Check(gravityBackend.SetGravity(tiltedGravity, &error),
                "gravity may be installed before the first local frame");
    ok &= Check(!gravityBackend.SetGravity(Eigen::Vector3d::Zero(), &error),
                "gravity magnitude must remain physically valid");
    ok &= Check(gravityBackend.Process(FirstFrame(), &gravityResult, &error),
                "tilted-gravity segment should accept its initial state");
    auto tiltedStationary = FirstFrame();
    tiltedStationary.initial_state.frame_id = 1;
    tiltedStationary.initial_state.timestamp = 0.1;
    tiltedStationary.imu_from_previous.reset(new IMU::Preintegrated(
        IMU::Bias(), Configuration(&camera).calibration));
    tiltedStationary.imu_from_previous->IntegrateNewMeasurement(
        Eigen::Vector3f(0.f, static_cast<float>(IMU::GRAVITY_VALUE), 0.f),
        Eigen::Vector3f::Zero(), 0.1f);
    ok &= Check(gravityBackend.Process(tiltedStationary, &gravityResult, &error) &&
                gravityResult.state.velocity_odom.norm() < 1e-6 &&
                gravityResult.state.odom_from_body.translation().norm() < 1e-6,
                "configured tilted gravity must drive local inertial prediction");
    ok &= Check(!gravityBackend.SetGravity(
                    Eigen::Vector3d(0.0, 0.0, -IMU::GRAVITY_VALUE), &error),
                "gravity cannot change after a segment has started");

    // Float-precision preintegrated rotations must be projected back to SO(3)
    // before conversion into a double-precision local pose.
    MapVioBackend rotationBackend{Configuration(&camera)};
    MapVioBackend::Result rotationResult;
    ok &= Check(rotationBackend.Process(FirstFrame(), &rotationResult, &error),
                "rotation precision test should accept its first frame");
    auto rotatingFrame = NextFrame(1, Configuration(&camera).calibration);
    rotatingFrame.imu_from_previous.reset(new IMU::Preintegrated(
        IMU::Bias(), Configuration(&camera).calibration));
    rotatingFrame.imu_from_previous->IntegrateNewMeasurement(
        Eigen::Vector3f(0.f, 0.f, static_cast<float>(IMU::GRAVITY_VALUE)),
        Eigen::Vector3f(0.07f, -0.11f, 0.03f), 0.1f);
    const bool rotationAccepted = rotationBackend.Process(
        rotatingFrame, &rotationResult, &error);
    ok &= Check(rotationAccepted,
                "float-precision IMU rotation must not abort local VIO");
    if (rotationAccepted) {
        const Eigen::Matrix3d rotation =
            rotationResult.state.odom_from_body.rotationMatrix();
        ok &= Check(rotation.allFinite() &&
                    (rotation * rotation.transpose() -
                     Eigen::Matrix3d::Identity()).norm() < 1e-12,
                    "propagated local rotation must remain orthogonal");
    }

    // A rejected non-metric frame leaves the backend empty.
    MapVioBackend invalidBackend{Configuration(&camera)};
    MapVioBackend::FrameInput invalid = FirstFrame();
    invalid.metric_ready = false;
    MapVioBackend::Result result;
    ok &= Check(!invalidBackend.Process(invalid, &result, &error),
                "non-metric frame must be rejected");
    ok &= Check(!invalidBackend.Snapshot(&result),
                "rejected transaction must leave an empty backend");

    // Without any map match, every accepted local state and its camera pose
    // remain available in the independent odometry frame. No map/global-pose
    // state is needed or emitted by this API.
    const auto localConfig = Configuration(&camera);
    MapVioBackend noMapBackend{localConfig};
    ok &= Check(ProcessSequence(&noMapBackend, localConfig, 4, {},
                                Sophus::SE3d(), &result, &error),
                "local-only VIO sequence should run without map anchors");
    ok &= Check(result.local_valid && !result.map_anchor_accepted &&
                result.map_relative_factors == 0 &&
                result.history_states.size() == 5 &&
                result.history_camera_from_odom.size() == 5,
                "local trajectory history must be complete without global alignment");
    bool localCamerasConsistent = result.history_states.size() == 5 &&
        result.history_camera_from_odom.size() == 5;
    for (std::size_t i = 0; localCamerasConsistent && i < 5; ++i) {
        const Sophus::SE3d expected =
            (result.history_states[i].odom_from_body *
             localConfig.calibration.mTbc.cast<double>()).inverse();
        localCamerasConsistent =
            (result.history_camera_from_odom[i].matrix() -
             expected.matrix()).norm() < 1e-10;
    }
    ok &= Check(localCamerasConsistent,
                "exported camera poses must use only the local odometry frame");

    // A single absolute map match cannot translate/rotate the local track.
    // It is only a stored endpoint for a later relative map-motion factor.
    MapVioBackend oneAnchorBackend{localConfig};
    MapVioBackend::Result oneAnchorResult;
    MapVioBackend::Result firstAnchorResult;
    const Sophus::SE3d arbitraryMapTransform(
        Sophus::SO3d::exp(Eigen::Vector3d(0.2, -0.1, 0.3)),
        Eigen::Vector3d(2.0, -1.0, 0.7));
    auto firstAnchoredFrame = FirstFrame();
    firstAnchoredFrame.has_map_anchor = true;
    firstAnchoredFrame.map_anchor = MakeAnchor(0, arbitraryMapTransform);
    bool oneAnchorOk = oneAnchorBackend.Process(
        firstAnchoredFrame, &firstAnchorResult, &error);
    for (uint64_t id = 1; oneAnchorOk && id <= 4; ++id) {
        oneAnchorOk = oneAnchorBackend.Process(
            NextFrame(id, localConfig.calibration), &oneAnchorResult, &error);
    }
    ok &= Check(oneAnchorOk && firstAnchorResult.map_anchor_accepted,
                "a lone trusted map anchor should be accepted");
    ok &= Check(oneAnchorResult.map_relative_factors == 0 &&
                SameLocalHistory(result, oneAnchorResult, 1e-6),
                "a lone map pose must not align or otherwise alter local SLAM");

    // Reliable, separated map matches constrain relative local motion. The
    // VIO-only path follows an accelerating IMU prediction; map observations
    // describe a constant-velocity path and should reduce that endpoint drift.
    const std::set<uint64_t> anchorFrames{0, 4, 8, 12, 16};
    const Sophus::SE3d identityMap;
    MapVioBackend baselineBackend{localConfig};
    MapVioBackend anchoredBackend{localConfig};
    MapVioBackend::Result baselineResult, anchoredResult;
    ok &= Check(ProcessSequence(&baselineBackend, localConfig, 16, {},
                                identityMap, &baselineResult, &error),
                "unanchored synthetic drift trajectory should process");
    ok &= Check(ProcessSequence(&anchoredBackend, localConfig, 16, anchorFrames,
                                identityMap, &anchoredResult, &error),
                "trusted map anchors should process through sliding windows");
    const double trueEndpointX = 1.6;
    const double baselineError = std::abs(
        CameraCenterX(baselineResult.state, localConfig.calibration) - trueEndpointX);
    const double anchoredError = std::abs(
        CameraCenterX(anchoredResult.state, localConfig.calibration) - trueEndpointX);
    auto fullWindowConfig = localConfig;
    fullWindowConfig.window_size = 32;
    MapVioBackend fullWindowBackend{fullWindowConfig};
    MapVioBackend::Result fullWindowResult;
    ok &= Check(ProcessSequence(&fullWindowBackend, fullWindowConfig, 16,
                                anchorFrames, identityMap, &fullWindowResult,
                                &error),
                "map-relative factors should process in a full pose window");
    const double fullWindowEndpointError = std::abs(
        CameraCenterX(fullWindowResult.state, fullWindowConfig.calibration) -
        trueEndpointX);
    auto highConfidenceMapConfig = fullWindowConfig;
    highConfidenceMapConfig.map_rotation_sigma_floor_rad = 1e-8;
    highConfidenceMapConfig.map_translation_sigma_floor_m = 1e-8;
    highConfidenceMapConfig.map_relative_huber_delta = 1e9;
    MapVioBackend highConfidenceMapBackend{highConfidenceMapConfig};
    MapVioBackend::Result highConfidenceMapResult;
    ok &= Check(ProcessSequence(&highConfidenceMapBackend,
                                highConfidenceMapConfig, 16, anchorFrames,
                                identityMap, &highConfidenceMapResult, &error),
                "high-confidence relative map constraints should optimize");
    const double highConfidenceMapError = std::abs(
        CameraCenterX(highConfidenceMapResult.state,
                      highConfidenceMapConfig.calibration) - trueEndpointX);
    ok &= Check(highConfidenceMapError < baselineError * 0.8,
                "strong relative map factors should correct local drift");

    // The map factor must apply translation confidence to translation
    // residuals. Keep rotation deliberately weak while making map-relative
    // translation highly reliable; this catches a residual/information order
    // mismatch even when an isotropic-covariance test would pass.
    auto translationConfidenceConfig = highConfidenceMapConfig;
    translationConfidenceConfig.map_rotation_sigma_floor_rad = 0.5;
    MapVioBackend translationConfidenceBackend{translationConfidenceConfig};
    MapVioBackend::Result translationConfidenceResult;
    ok &= Check(ProcessSequence(&translationConfidenceBackend,
                                translationConfidenceConfig, 16, anchorFrames,
                                identityMap, &translationConfidenceResult,
                                &error),
                "translation-confident map factors should optimize");
    const double translationConfidenceError = std::abs(
        CameraCenterX(translationConfidenceResult.state,
                      translationConfidenceConfig.calibration) -
        trueEndpointX);
    ok &= Check(translationConfidenceError < baselineError * 0.8,
                "translation covariance must weight translation residuals");

    // Conversely, a reliable map-relative rotation should correct angular
    // drift even when map translation is intentionally uncertain.
    auto rotationConfidenceConfig = highConfidenceMapConfig;
    rotationConfidenceConfig.map_translation_sigma_floor_m = 0.5;
    MapVioBackend rotationBaselineBackend{rotationConfidenceConfig};
    MapVioBackend rotationAnchoredBackend{rotationConfidenceConfig};
    MapVioBackend::Result rotationBaselineResult, rotationAnchoredResult;
    ok &= Check(ProcessSequence(&rotationBaselineBackend,
                                rotationConfidenceConfig, 16, {}, identityMap,
                                &rotationBaselineResult, &error, -1, -1,
                                0.0f, 0.35f, 0.0),
                "unanchored synthetic angular drift trajectory should process");
    ok &= Check(ProcessSequence(&rotationAnchoredBackend,
                                rotationConfidenceConfig, 16, anchorFrames,
                                identityMap, &rotationAnchoredResult, &error,
                                -1, -1, 0.0f, 0.35f, 0.0),
                "rotation-confident map factors should optimize");
    const double baselineRotationError =
        rotationBaselineResult.state.odom_from_body.so3().log().norm();
    const double anchoredRotationError =
        rotationAnchoredResult.state.odom_from_body.so3().log().norm();
    ok &= Check(anchoredRotationError < baselineRotationError * 0.5,
                "rotation covariance must weight rotation residuals");

    ok &= Check(anchoredResult.local_valid && anchoredResult.map_anchor_accepted &&
                anchoredResult.map_relative_factors > 0,
                "accepted map matches should create relative factors in the local graph");
    ok &= Check(anchoredResult.marginalized_frames > 0 &&
                anchoredResult.history_states.size() == 17 &&
                anchoredResult.window_states.size() == localConfig.window_size &&
                anchoredResult.prior_dimension > 0,
                "relative anchor information must survive active-window sliding");
    ok &= Check(baselineError > 0.5 &&
                std::isfinite(anchoredResult.map_relative_rmse_m),
                "VIO-only model drift and map-relative residuals must be reported");

    // Change the map coordinate frame by a common left transform on every
    // T_map_camera anchor. Relative measurements are unchanged, so the local
    // optimized history must also be unchanged.
    const Sophus::SE3d changedMapFrame(
        Sophus::SO3d::exp(Eigen::Vector3d(-0.25, 0.18, 0.31)),
        Eigen::Vector3d(-2.3, 1.7, 0.9));
    MapVioBackend transformedMapBackend{localConfig};
    MapVioBackend::Result transformedMapResult;
    ok &= Check(ProcessSequence(&transformedMapBackend, localConfig, 16,
                                anchorFrames, changedMapFrame,
                                &transformedMapResult, &error),
                "map-frame transformed anchors should be accepted");
    // The short-window estimate includes repeated float IMU repropagation,
    // finite nonlinear solves and Schur retirement. Sub-millimetre numerical
    // differences are below its 5-cm map noise floor; the full raw-measurement
    // graph below retains the stricter coordinate-invariance requirement.
    const bool transformedSame = SameLocalHistory(anchoredResult,
                                                   transformedMapResult, 1e-3);
    if(!transformedSame && anchoredResult.history_states.size() ==
       transformedMapResult.history_states.size()) {
        double maxDifference = 0.0;
        for(std::size_t index = 0; index < anchoredResult.history_states.size(); ++index)
            maxDifference = std::max(maxDifference,
                (anchoredResult.history_states[index].odom_from_body.matrix() -
                 transformedMapResult.history_states[index].odom_from_body.matrix()).norm());
        std::cerr << "transformed map history max difference=" << maxDifference << std::endl;
    }
    ok &= Check(transformedSame,
                "a common map-frame transform must preserve the sliding local solution within 1 mm");
    MapVioBackend transformedFullWindowBackend{fullWindowConfig};
    MapVioBackend::Result transformedFullWindowResult;
    ok &= Check(ProcessSequence(&transformedFullWindowBackend, fullWindowConfig,
                                16, anchorFrames, changedMapFrame,
                                &transformedFullWindowResult, &error),
                "a map-frame transform should preserve the full raw-measurement graph");
    ok &= Check(SameLocalHistory(fullWindowResult, transformedFullWindowResult, 2e-5),
                "full-window coordinate invariance must hold without a map/SLAM transform");

    // Invalid covariance and a geometrically inconsistent high-innovation
    // PnP match are rejected as map constraints. They must not damage the
    // continuously estimated local trajectory.
    auto shortConfig = localConfig;
    shortConfig.maximum_anchor_translation_innovation_m = 1.0;
    MapVioBackend cleanShortBackend{shortConfig};
    MapVioBackend rejectedAnchorBackend{shortConfig};
    MapVioBackend::Result cleanShortResult, rejectedAnchorResult;
    ok &= Check(ProcessSequence(&cleanShortBackend, shortConfig, 8, {},
                                identityMap, &cleanShortResult, &error),
                "short baseline should process");
    ok &= Check(ProcessSequence(&rejectedAnchorBackend, shortConfig, 8, {0},
                                identityMap, &rejectedAnchorResult, &error,
                                2, 4),
                "invalid and high-innovation anchors must not reject VIO frames");
    ok &= Check(rejectedAnchorResult.rejected_map_anchors >= 2 &&
                rejectedAnchorResult.local_valid &&
                rejectedAnchorResult.map_relative_factors == 0,
                "bad map matches should be counted and excluded from the graph");
    ok &= Check(SameLocalHistory(cleanShortResult, rejectedAnchorResult, 1e-6),
                "rejected map matches must leave the local trajectory unchanged");

    // Adding only an exactly propagated IMU state does not change the old
    // measurement objective: the new interval can have zero residual. The
    // first velocity prior must keep its original observed mean rather than
    // follow the estimate that a relative map measurement just corrected.
    auto frozenSeedConfig = Configuration(&camera);
    frozenSeedConfig.window_size = 16;
    frozenSeedConfig.iterations = 24;
    frozenSeedConfig.export_current_state_prior = true;
    MapVioBackend frozenSeedBackend{frozenSeedConfig};
    MapVioBackend::Result frozenSeedResult;
    auto frozenFirst = FirstFrame();
    frozenFirst.has_map_anchor = true;
    frozenFirst.map_anchor = MakeAnchor(0, identityMap);
    bool frozenSeedOk = frozenSeedBackend.Process(
        frozenFirst, &frozenSeedResult, &error);
    auto frozenSecond = NextFrame(1, frozenSeedConfig.calibration, 0.0f);
    frozenSecond.has_map_anchor = true;
    frozenSecond.map_anchor = MakeAnchor(1, identityMap);
    frozenSeedOk = frozenSeedOk && frozenSeedBackend.Process(
        frozenSecond, &frozenSeedResult, &error);
    const double velocityAfterMeasurement = frozenSeedOk
        ? frozenSeedResult.window_states.front().velocity_odom.x() : 0.0;
    for(uint64_t id = 2; frozenSeedOk && id <= 4; ++id)
        frozenSeedOk = frozenSeedBackend.Process(
            NextFrame(id, frozenSeedConfig.calibration, 0.0f),
            &frozenSeedResult, &error);
    ok &= Check(frozenSeedOk && frozenSeedResult.state_prior_valid &&
                velocityAfterMeasurement > 0.2 &&
                velocityAfterMeasurement < 0.8 &&
                std::abs(frozenSeedResult.window_states.front().velocity_odom.x() -
                         velocityAfterMeasurement) < 1e-3,
                "initial velocity measurement must stay frozen during later IMU-only propagation");

    // Pure camera rotation supplies several image measurements but no point
    // depth. These pixels must not make the undamped 15-D marginal singular.
    auto pointConfig = Configuration(&camera);
    pointConfig.window_size = 8;
    pointConfig.iterations = 8;
    pointConfig.export_current_state_prior = true;
    const Eigen::Vector3d localPoint(0.5, 0.2, 5.0);
    MapVioBackend noParallaxBackend{pointConfig};
    MapVioBackend::Result noParallaxResult;
    bool noParallaxOk = true;
    for(uint64_t id = 0; noParallaxOk && id <= 3; ++id) {
        auto input = id == 0 ? FirstFrame() :
            NextFrame(id, pointConfig.calibration, 0.0f, 0.1f);
        const Sophus::SE3d odomFromBody(
            Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.01 * id)),
            Eigen::Vector3d::Zero());
        input.local_observations.push_back(ObserveLocalPoint(
            id, odomFromBody.inverse(), localPoint));
        noParallaxOk = noParallaxBackend.Process(
            input, &noParallaxResult, &error);
    }
    ok &= Check(noParallaxOk && noParallaxResult.state_prior_valid &&
                noParallaxResult.local_visual_factors == 0 &&
                noParallaxResult.unobservable_local_landmarks == 1 &&
                noParallaxResult.window_landmarks.empty(),
                "pure-rotation bearings must preserve the IMU marginal without fake depth");

    // Conversely, ordinary translated views retain their measured point
    // depth and remain part of the joint visual/IMU state marginal.
    MapVioBackend parallaxBackend{pointConfig};
    MapVioBackend::Result parallaxResult;
    bool parallaxOk = true;
    for(uint64_t id = 0; parallaxOk && id <= 3; ++id) {
        auto input = id == 0 ? FirstFrame() :
            NextFrame(id, pointConfig.calibration, 0.0f);
        if(id == 0) input.initial_state.velocity_odom.x() = 1.0;
        const Sophus::SE3d odomFromBody(
            Sophus::SO3d(), Eigen::Vector3d(0.1 * id, 0.0, 0.0));
        input.local_observations.push_back(ObserveLocalPoint(
            id, odomFromBody.inverse(), localPoint));
        parallaxOk = parallaxBackend.Process(input, &parallaxResult, &error);
    }
    ok &= Check(parallaxOk && parallaxResult.state_prior_valid &&
                parallaxResult.local_visual_factors == 4 &&
                parallaxResult.unobservable_local_landmarks == 0 &&
                parallaxResult.window_landmarks.size() == 1,
                "observable translated local points must remain in the joint VIO graph");

    // Outlier rejection can leave a previously triangulatable free point
    // with a single bearing. Keep the IMU posterior, omit the unmeasured 3-D
    // point, and do not write a damping-dependent depth back to Tracker.
    auto orphanConfig = pointConfig;
    // This fixture has an independently measured initial velocity. A weak
    // velocity prior would let one free point explain the false bearing by
    // changing both depth and camera motion, so it would not be an outlier.
    orphanConfig.initial_velocity_sigma_mps = 1e-3;
    MapVioBackend orphanBackend{orphanConfig};
    MapVioBackend::Result orphanResult;
    auto orphanFirst = FirstFrame();
    orphanFirst.initial_state.velocity_odom.x() = 1.0;
    orphanFirst.local_observations.push_back(ObserveLocalPoint(
        0, Sophus::SE3d(), localPoint, 1e4));
    bool orphanOk = orphanBackend.Process(orphanFirst, &orphanResult, &error);
    auto orphanNext = NextFrame(1, pointConfig.calibration, 0.0f);
    auto badBearing = ObserveLocalPoint(1,
        Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(-0.1, 0.0, 0.0)),
        localPoint);
    badBearing.pixel.y() += 100.0;
    orphanNext.local_observations.push_back(badBearing);
    orphanOk = orphanOk && orphanBackend.Process(
        orphanNext, &orphanResult, &error);
    ok &= Check(orphanOk && orphanResult.state_prior_valid &&
                orphanResult.local_visual_factors == 0 &&
                orphanResult.unobservable_local_landmarks == 1 &&
                orphanResult.window_landmarks.empty(),
                "outlier rejection must not leave a single-view free point in the state Hessian");

    // Sliding retires the first strong bearing into a rank-two point prior.
    // The retained raw views initially supply its depth. A new independent
    // map-relative rotation makes those raw image associations outliers;
    // the prior's point key must not be mistaken for measured 3-D depth.
    auto priorPointConfig = pointConfig;
    priorPointConfig.window_size = 2;
    priorPointConfig.iterations = 24;
    priorPointConfig.initial_velocity_sigma_mps = 1e-3;
    priorPointConfig.initial_gyro_bias_sigma = 1.0;
    priorPointConfig.trust_high_quality_relative_factors = true;
    priorPointConfig.map_rotation_sigma_floor_rad = 1e-4;
    priorPointConfig.map_translation_sigma_floor_m = 1e-4;
    priorPointConfig.maximum_anchor_rotation_innovation_rad = 3.0;
    MapVioBackend priorPointBackend{priorPointConfig};
    MapVioBackend::Result priorPointResult;
    // An off-axis feature makes a modest camera rotation visibly reject the
    // retained bearings, without demanding an extreme inertial correction.
    const Eigen::Vector3d priorLocalPoint(1.5, 1.5, 5.0);
    bool priorPointOk = true;
    for(uint64_t id = 0; priorPointOk && id <= 2; ++id) {
        auto input = id == 0 ? FirstFrame() :
            NextFrame(id, priorPointConfig.calibration, 0.0f);
        if(id == 0) {
            input.initial_state.velocity_odom.x() = 1.0;
            input.has_map_anchor = true;
            input.map_anchor = MakeAnchor(0, identityMap);
        }
        input.local_observations.push_back(ObserveLocalPoint(id,
            Sophus::SE3d(Sophus::SO3d(), Eigen::Vector3d(-0.1 * id, 0.0, 0.0)),
            priorLocalPoint, id == 0 ? 1e6 : 1.0));
        priorPointOk = priorPointBackend.Process(input, &priorPointResult, &error);
    }
    const auto reportPriorPoint = [&](const char* stage) {
        std::cout << "prior-point " << stage << " ok=" << priorPointOk
                  << " error=" << error
                  << " frames=" << priorPointResult.window_states.size()
                  << " map_relative=" << priorPointResult.map_relative_factors
                  << " pixels=" << priorPointResult.local_visual_factors
                  << " landmarks=" << priorPointResult.window_landmarks.size()
                  << " prior_dimension=" << priorPointResult.prior_dimension
                  << " prior_sources=" << priorPointResult.prior_measurements
                  << " yaw_rad=" << priorPointResult.state.odom_from_body.so3().log().z()
                  << std::endl;
    };
    reportPriorPoint("after-first-slide");
    ok &= Check(priorPointOk && priorPointResult.state_prior_valid &&
                priorPointResult.prior_dimension == 18 &&
                priorPointResult.prior_measurements == 7 &&
                priorPointResult.window_landmarks.size() == 1,
                "raw views must complete the depth of a retained rank-two point prior");
    auto correctedView = NextFrame(3, priorPointConfig.calibration, 0.0f);
    correctedView.has_map_anchor = true;
    correctedView.map_anchor = MakeAnchor(3, identityMap);
    correctedView.map_anchor.camera_from_map = Sophus::SE3d(
        Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.3)),
        Eigen::Vector3d(0.3, 0.0, 0.0)).inverse();
    priorPointOk = priorPointOk && priorPointBackend.Process(
        correctedView, &priorPointResult, &error);
    reportPriorPoint("after-outlier-correction");
    ok &= Check(priorPointOk && priorPointResult.state_prior_valid &&
                priorPointResult.map_relative_factors == 1 &&
                priorPointResult.local_visual_factors == 0 &&
                priorPointResult.prior_dimension == 15 &&
                priorPointResult.prior_measurements == 10 &&
                priorPointResult.window_landmarks.empty(),
                "outlier rejection must safely retire a rank-two Schur point prior");
    for(uint64_t id = 4; priorPointOk && id <= 5; ++id) {
        auto input = NextFrame(id, priorPointConfig.calibration, 0.0f);
        const Sophus::SE3d odomFromBody(
            Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.1 * id)),
            Eigen::Vector3d(0.1 * id, 0.0, 0.0));
        input.local_observations.push_back(ObserveLocalPoint(
            id, odomFromBody.inverse(), priorLocalPoint));
        priorPointOk = priorPointBackend.Process(input, &priorPointResult, &error);
    }
    reportPriorPoint("after-new-baseline");
    ok &= Check(priorPointOk && priorPointResult.state_prior_valid &&
                priorPointResult.local_visual_factors == 2 &&
                priorPointResult.prior_dimension == 21 &&
                priorPointResult.prior_measurements == 16 &&
                priorPointResult.window_landmarks.size() == 1,
                "retired pixels must not be reused when a new measured baseline reacquires the point");

    // A low landmark budget must not be occupied forever by stale single-view
    // seeds. Keep a fresh seed's reobservation opportunity, and consume a
    // retired seed's raw bearing exactly once before the same ID returns.
    auto seedConfig = pointConfig;
    seedConfig.window_size = 8;
    seedConfig.maximum_landmarks = 2;
    seedConfig.initial_velocity_sigma_mps = 1e-3;
    MapVioBackend seedBackend{seedConfig};
    MapVioBackend::Result seedResult;
    const Eigen::Vector3d returningPoint(0.6, 0.3, 4.0);
    const auto observeSeed = [&](uint64_t frame, uint64_t landmark,
                                 const Eigen::Vector3d& position) {
        auto observation = ObserveLocalPoint(frame,
            Sophus::SE3d(Sophus::SO3d(),
                        Eigen::Vector3d(-0.1 * frame, 0.0, 0.0)), position);
        observation.landmark_id = landmark;
        observation.measurement_id = (frame << 32) | landmark;
        return observation;
    };
    auto seedFirst = FirstFrame();
    seedFirst.initial_state.velocity_odom.x() = 1.0;
    seedFirst.local_observations = {
        observeSeed(0, 11, returningPoint),
        observeSeed(0, 12, Eigen::Vector3d(-0.2, 0.4, 4.0))};
    auto repeatedBearing = seedFirst.local_observations.front();
    repeatedBearing.measurement_id = 111;
    seedFirst.local_observations.push_back(repeatedBearing);
    bool seedOk = seedBackend.Process(seedFirst, &seedResult, &error);
    auto tooSoon = NextFrame(1, seedConfig.calibration, 0.0f);
    tooSoon.local_observations.push_back(observeSeed(1, 77, localPoint));
    seedOk = seedOk && seedBackend.Process(tooSoon, &seedResult, &error);
    ok &= Check(seedOk && seedResult.recycled_single_view_landmarks == 0 &&
                seedResult.budget_rejected_local_observations == 1,
                "a fresh single-view seed must keep a near-term reobservation opportunity");
    auto freshSeed = NextFrame(2, seedConfig.calibration, 0.0f);
    freshSeed.local_observations.push_back(observeSeed(2, 77, localPoint));
    auto conflictingSeed = freshSeed;
    auto conflictingSeedPixel = conflictingSeed.local_observations.front();
    conflictingSeedPixel.pixel.x() += 10.0;
    conflictingSeed.local_observations.push_back(conflictingSeedPixel);
    ok &= Check(!seedBackend.Process(conflictingSeed, &seedResult, &error),
                "seed recycling must roll back when a later measurement identity is invalid");
    seedOk = seedOk && seedBackend.Process(freshSeed, &seedResult, &error);
    ok &= Check(seedOk && seedResult.recycled_single_view_landmarks == 2 &&
                seedResult.budget_rejected_local_observations == 0 &&
                seedResult.state_prior_valid,
                "stale free single-view seeds must release the budget transactionally for fresh pixels");
    auto freshBaseline = NextFrame(3, seedConfig.calibration, 0.0f);
    freshBaseline.local_observations.push_back(observeSeed(3, 77, localPoint));
    seedOk = seedOk && seedBackend.Process(freshBaseline, &seedResult, &error);
    ok &= Check(seedOk && seedResult.local_visual_factors == 2 &&
                seedResult.window_landmarks.size() == 1,
                "new measured parallax must remain available after stale seed recycling");
    for(uint64_t frame = 4; seedOk && frame <= 5; ++frame) {
        auto input = NextFrame(frame, seedConfig.calibration, 0.0f);
        input.local_observations.push_back(observeSeed(frame, 11, returningPoint));
        seedOk = seedBackend.Process(input, &seedResult, &error);
    }
    ok &= Check(seedOk && seedResult.local_visual_factors == 4 &&
                seedResult.window_landmarks.size() == 2 &&
                seedResult.prior_measurements == 0 &&
                seedResult.budget_rejected_local_observations == 0,
                "a returning landmark ID must use only its new bearings without replaying the retired row");

    // A stale measured track releases its slot into an independent Schur
    // factor before the first IMU slide. Compare its nonzero-gradient current
    // marginal against the same raw-pixel graph, then reopen it and slide.
    auto closedConfig = seedConfig;
    closedConfig.maximum_landmarks = 1;
    closedConfig.window_size = 7;
    closedConfig.iterations = 1;
    auto openConfig = closedConfig;
    openConfig.maximum_landmarks = 8;
    MapVioBackend closedBackend{closedConfig};
    MapVioBackend openBackend{openConfig};
    MapVioBackend::Result closedResult, openResult;
    bool closedOk = true;
    bool closedNonzeroGradient = false;
    for(uint64_t frame = 0; closedOk && frame <= 14; ++frame) {
        auto input = frame == 0 ? FirstFrame() :
            NextFrame(frame, closedConfig.calibration, 0.0f);
        if(frame == 0) input.initial_state.velocity_odom.x() = 1.0;
        if(frame <= 1 || frame == 6) {
            auto pixel = observeSeed(frame, 77, localPoint);
            if(frame == 1) pixel.pixel.y() += 0.001;
            input.local_observations.push_back(pixel);
        }
        if(frame == 3 || frame == 4)
            input.local_observations.push_back(
                observeSeed(frame, 88, returningPoint));
        if(frame == 14)
            input.local_observations.push_back(
                observeSeed(frame, 88, returningPoint));
        closedOk = closedBackend.Process(input, &closedResult, &error) &&
                   openBackend.Process(input, &openResult, &error);
        if(!closedOk) {
            std::cerr << "closed-track frame=" << frame << " error=" << error
                      << std::endl;
            break;
        }
        if(frame == 3) {
            closedNonzeroGradient = closedResult.state_prior_gradient.norm() > 1e-8;
            const double information_error =
                (closedResult.state_prior_information -
                 openResult.state_prior_information).norm() /
                std::max(1.0, openResult.state_prior_information.norm());
            const double gradient_error =
                (closedResult.state_prior_gradient -
                 openResult.state_prior_gradient).norm();
            std::cout << "closed-track Schur information_error=" << information_error
                      << " gradient_error=" << gradient_error
                      << " gradient=" << closedResult.state_prior_gradient.norm()
                      << std::endl;
            ok &= Check(closedResult.retired_multiview_landmarks == 1 &&
                        closedResult.retired_multiview_pixels == 2 &&
                        closedResult.track_prior_factors == 1 &&
                        closedResult.track_prior_measurements == 2 &&
                        closedResult.prior_measurements == 0 &&
                        closedResult.budget_rejected_local_observations == 0,
                        "closed raw pixels must become one independent source-backed factor without losing the initial gauge");
            ok &= Check(information_error < 1e-4,
                        "closed-track Schur must preserve current information near its linearization");
        }
        if(frame == 4)
            ok &= Check(closedResult.local_visual_factors == 2 &&
                        closedResult.window_landmarks.size() == 1,
                        "slot retirement must admit a fresh translated two-view point");
        if(frame == 6)
            ok &= Check(closedResult.reopened_multiview_landmarks == 1 &&
                        closedResult.retired_multiview_landmarks == 1 &&
                        closedResult.local_visual_factors == 3 &&
                        closedResult.track_prior_measurements == 2 &&
                        closedResult.budget_rejected_local_observations == 0,
                        "unabsorbed track reopening must restore old rows once and close another stale track");
        if(frame > 0)
            ok &= Check(closedResult.state_prior_valid &&
                        closedResult.budget_rejected_local_observations == 0 &&
                        closedResult.history_states.size() == frame + 1 &&
                        (closedResult.history_states.front().odom_from_body.matrix() -
                         Sophus::SE3d().matrix()).norm() < 1e-10,
                        "track factors must preserve undamped observability, gauge and continuous IMU history");
        if(frame == 14)
            ok &= Check(closedResult.track_prior_factors == 0 &&
                        closedResult.reopened_multiview_landmarks == 0 &&
                        closedResult.prior_measurements == 32,
                        "an absorbed episode must never replay old raw rows when its landmark ID returns");
    }
    ok &= Check(closedOk && closedNonzeroGradient,
                "closed-track regression must exercise a real nonzero Schur gradient");

    auto aliasTrackConfig = closedConfig;
    aliasTrackConfig.window_size = 3;
    aliasTrackConfig.maximum_active_anchors = 2;
    MapVioBackend aliasTrackBackend{aliasTrackConfig};
    MapVioBackend::Result aliasTrackResult;
    bool aliasTrackOk = true;
    bool aliasTrackAbsorbed = false;
    for(uint64_t frame = 0; aliasTrackOk && frame <= 7; ++frame) {
        auto input = frame == 0 ? FirstFrame() :
            NextFrame(frame, aliasTrackConfig.calibration, 0.0f);
        if(frame == 0) input.initial_state.velocity_odom.x() = 1.0;
        input.has_map_anchor = true;
        input.map_anchor = MakeAnchor(frame, identityMap);
        if(frame <= 1) input.local_observations.push_back(
            observeSeed(frame, 77, localPoint));
        if(frame == 3 || frame == 4) input.local_observations.push_back(
            observeSeed(frame, 88, returningPoint));
        aliasTrackOk = aliasTrackBackend.Process(input, &aliasTrackResult, &error);
        if(!aliasTrackOk) {
            std::cerr << "closed-track alias frame=" << frame << " error=" << error
                      << std::endl;
            break;
        }
        if(frame == 3)
            ok &= Check(aliasTrackResult.retired_multiview_landmarks == 1 &&
                        aliasTrackResult.track_prior_measurements == 2,
                        "a first-pose anchor alias must keep closed pixels separate on its raw-frame slide");
        if(frame >= 5 && aliasTrackResult.track_prior_factors == 0)
            aliasTrackAbsorbed = true;
        // A single-view pixel has no graph row until it has another view.
        const std::size_t measured_pixels = frame >= 4 ? 4 :
            (frame >= 1 ? 2 : 0);
        const std::size_t consumed_anchors = frame > 2 ? frame - 2 : 0;
        const std::size_t retained_map_sources = frame - consumed_anchors;
        const std::size_t retained_pixel_sources = frame >= 7 ? 0 :
            (frame >= 6 ? 1 : (frame >= 4 ? 2 :
             (frame <= 2 && frame >= 1 ? 2 : 0)));
        const std::size_t ledger = aliasTrackResult.prior_measurements +
            aliasTrackResult.track_prior_measurements +
            retained_pixel_sources +
            retained_map_sources +
            3 * (aliasTrackResult.window_states.size() - 1) +
            (aliasTrackResult.prior_measurements == 0 ? 3 : 0);
        std::cout << "closed-track alias ledger frame=" << frame
                  << " prior=" << aliasTrackResult.prior_measurements
                  << " tracks=" << aliasTrackResult.track_prior_measurements
                  << " ledger=" << ledger
                  << " expected=" << 3 + 3 * frame + frame + measured_pixels
                  << std::endl;
        ok &= Check(ledger == 3 + 3 * frame + frame + measured_pixels,
                    "canonical anchor pruning must consume every closed pixel and map-relative source exactly once");
    }
    ok &= Check(aliasTrackOk && aliasTrackAbsorbed,
                "closed-track alias fixture must reach real anchor pruning and absorption");

    // Multi-view points with unobservable depth still carry measured bearing
    // relationships. A budget request must not permanently discard their raw
    // views just because the current point-depth block has a null direction.
    auto rotationBudgetConfig = pointConfig;
    rotationBudgetConfig.maximum_landmarks = 1;
    MapVioBackend rotationBudgetBackend{rotationBudgetConfig};
    MapVioBackend::Result rotationBudgetResult;
    bool rotationBudgetOk = true;
    for(uint64_t frame = 0; rotationBudgetOk && frame <= 3; ++frame) {
        auto input = frame == 0 ? FirstFrame() :
            NextFrame(frame, rotationBudgetConfig.calibration, 0.0f);
        if(frame <= 1) input.local_observations.push_back(
            ObserveLocalPoint(frame, Sophus::SE3d(), localPoint));
        if(frame == 3) input.local_observations.push_back(
            observeSeed(frame, 11, returningPoint));
        rotationBudgetOk = rotationBudgetBackend.Process(
            input, &rotationBudgetResult, &error);
    }
    ok &= Check(rotationBudgetOk &&
                rotationBudgetResult.recycled_single_view_landmarks == 0 &&
                rotationBudgetResult.retired_multiview_landmarks == 1 &&
                rotationBudgetResult.track_prior_measurements == 2 &&
                rotationBudgetResult.budget_rejected_local_observations == 0,
                "rank-two bearing tracks must retain direction information in Schur while releasing their point slot");

    auto protectedConfig = seedConfig;
    protectedConfig.window_size = 2;
    protectedConfig.maximum_landmarks = 1;
    MapVioBackend protectedBackend{protectedConfig};
    MapVioBackend::Result protectedResult;
    bool protectedOk = true;
    for(uint64_t frame = 0; protectedOk && frame <= 4; ++frame) {
        auto input = frame == 0 ? FirstFrame() :
            NextFrame(frame, protectedConfig.calibration, 0.0f);
        if(frame == 0) input.initial_state.velocity_odom.x() = 1.0;
        if(frame <= 2) input.local_observations.push_back(
            observeSeed(frame, 77, localPoint));
        if(frame == 4) input.local_observations.push_back(
            observeSeed(frame, 11, returningPoint));
        protectedOk = protectedBackend.Process(input, &protectedResult, &error);
    }
    ok &= Check(protectedOk && protectedResult.state_prior_valid &&
                protectedResult.recycled_single_view_landmarks == 0 &&
                protectedResult.budget_rejected_local_observations == 1,
                "a Schur point key with one stale retained bearing must be protected until measured retirement");

    // Robust map factors can legitimately trade a larger outlier's raw
    // chi-square for a lower measurement objective. Rejecting that update by
    // raw chi-square would reset a healthy IMU window during map disagreement.
    auto robustConfig = localConfig;
    robustConfig.window_size = 32;
    robustConfig.iterations = 12;
    robustConfig.initial_velocity_sigma_mps = 0.01;
    robustConfig.map_translation_sigma_floor_m = 0.03;
    robustConfig.map_relative_huber_delta = 0.05;
    robustConfig.maximum_anchor_translation_innovation_m = 10.0;
    robustConfig.export_current_state_prior = true;
    MapVioBackend robustBackend{robustConfig};
    MapVioBackend::Result robustResult;
    bool robustOk = true;
    for(uint64_t frame = 0; robustOk && frame <= 16; ++frame) {
        auto input = frame == 0 ? FirstFrame() :
            NextFrame(frame, robustConfig.calibration, 0.0f);
        if(frame == 0) input.initial_state.velocity_odom.x() = 1.0;
        if(frame % 4 == 0) {
            input.has_map_anchor = true;
            input.map_anchor = MakeAnchor(frame, identityMap,
                0.1 * frame + (frame == 8 ? 0.1 : 0.0));
        }
        robustOk = robustBackend.Process(input, &robustResult, &error);
    }
    std::cout << "robust-objective ok=" << robustOk << " error=" << error
              << " robust=" << robustResult.initial_cost << "->"
              << robustResult.final_cost << " raw="
              << robustResult.initial_raw_cost << "->"
              << robustResult.final_raw_cost << std::endl;
    ok &= Check(robustOk && robustResult.state_prior_valid &&
                robustResult.final_cost < robustResult.initial_cost - 1e-3 &&
                robustResult.final_raw_cost > robustResult.initial_raw_cost + 0.1,
                "a true robust-cost decrease must be accepted even when raw outlier chi-square grows");

    // Duplicate local feature measurements may be de-duplicated, while an
    // identity collision with a different pixel is a transactional error.
    MapVioBackend transactionBackend{localConfig};
    MapVioBackend::Result transactionResult;
    ok &= Check(transactionBackend.Process(FirstFrame(), &transactionResult,
                                          &error),
                "transaction test should accept its first frame");
    MapVioBackend::LocalObservation observation;
    observation.measurement_id = 42;
    observation.landmark_id = 9;
    observation.pixel = Eigen::Vector2d(320.0, 240.0);
    observation.initial_point_odom = Eigen::Vector3d(0.0, 0.0, 3.0);
    MapVioBackend::FrameInput duplicate = NextFrame(
        1, localConfig.calibration);
    duplicate.local_observations = {observation, observation};
    ok &= Check(transactionBackend.Process(duplicate, &transactionResult,
                                          &error) &&
                transactionResult.duplicate_observations == 1,
                "identical local measurement identities may be de-duplicated");

    MapVioBackend::FrameInput conflicting = NextFrame(
        2, localConfig.calibration);
    conflicting.local_observations.push_back(observation);
    auto conflictingObservation = observation;
    conflictingObservation.pixel.x() += 2.0;
    conflicting.local_observations.push_back(conflictingObservation);
    ok &= Check(!transactionBackend.Process(conflicting, &transactionResult,
                                             &error),
                "one measurement identity cannot name different image pixels");
    MapVioBackend::Result afterConflict;
    ok &= Check(transactionBackend.Snapshot(&afterConflict) &&
                afterConflict.state.frame_id == 1 &&
                transactionResult.state.frame_id == 1,
                "failed append must preserve the last accepted local state");

    // A nonfinite objective is rejected transactionally even after local
    // feature observations have entered the active visual graph.
    MapVioBackend::FrameInput unstable = NextFrame(
        2, localConfig.calibration);
    auto hugePixel = observation;
    hugePixel.measurement_id = 43;
    hugePixel.pixel = Eigen::Vector2d(1e200, 1e200);
    unstable.local_observations.push_back(hugePixel);
    ok &= Check(!transactionBackend.Process(unstable, &transactionResult,
                                             &error),
                "nonfinite visual objective must reject the candidate frame");
    MapVioBackend::Result afterSolveReject;
    ok &= Check(transactionBackend.Snapshot(&afterSolveReject) &&
                afterSolveReject.state.frame_id == 1 &&
                transactionResult.state.frame_id == 1,
                "failed optimization must not mutate accepted local history");

    // The bounded active window retains all accepted local states in its
    // segment history, and its Schur prior remains active after a slide.
    MapVioBackend historyBackend{localConfig};
    MapVioBackend::Result historyResult;
    bool sequenceOk = historyBackend.Process(
        FirstFrame(), &historyResult, &error);
    for (uint64_t id = 1; sequenceOk && id <= 4; ++id) {
        sequenceOk = historyBackend.Process(
            NextFrame(id, localConfig.calibration), &historyResult, &error);
        if (id == 3) {
            ok &= Check(historyResult.prior_dimension > 0 &&
                        historyResult.prior_measurements > 0,
                        "window slide should create a measurement-backed Schur prior");
        }
    }
    ok &= Check(sequenceOk && historyResult.history_states.size() == 5 &&
                historyResult.window_states.size() == localConfig.window_size &&
                historyResult.marginalized_frames == 2,
                "local history must preserve marginalized frames in order");
    ok &= Check(historyResult.prior_dimension > 0 &&
                std::isfinite(historyResult.initial_cost) &&
                std::isfinite(historyResult.final_cost) &&
                historyResult.final_cost <= historyResult.initial_cost + 1e-6,
                "the marginalized local prior must participate in later solves");
    bool orderedHistory = historyResult.history_states.size() == 5;
    for (std::size_t i = 0; orderedHistory && i < 5; ++i)
        orderedHistory = historyResult.history_states[i].frame_id == i;
    ok &= Check(orderedHistory,
                "local segment history must remain ordered after marginalization");

    MapVioBackend lightweightBackend{localConfig};
    MapVioBackend::Result lightweightResult;
    bool lightweightOk = lightweightBackend.Process(
        FirstFrame(), &lightweightResult, &error, false);
    for (uint64_t id = 1; lightweightOk && id <= 4; ++id) {
        lightweightOk = lightweightBackend.Process(
            NextFrame(id, localConfig.calibration), &lightweightResult,
            &error, false);
    }
    ok &= Check(lightweightOk && lightweightResult.history_states.empty() &&
                lightweightResult.history_camera_from_odom.empty() &&
                lightweightResult.window_states.size() == localConfig.window_size,
                "per-frame processing can omit history materialization");
    MapVioBackend::Result completeHistory;
    ok &= Check(lightweightBackend.Snapshot(&completeHistory, true) &&
                completeHistory.history_states.size() == 5 &&
                completeHistory.history_camera_from_odom.size() == 5,
                "a segment snapshot should materialize complete local history");

    const uint64_t priorSegment = historyResult.history_segment_id;
    historyBackend.Reset();
    ok &= Check(historyBackend.Process(FirstFrame(), &historyResult, &error),
                "reset should start a new independent local segment");
    ok &= Check(historyResult.history_segment_id == priorSegment + 1 &&
                historyResult.history_states.size() == 1 &&
                historyResult.history_states.front().frame_id == 0 &&
                historyResult.history_camera_from_odom.size() == 1,
                "Reset must clear the old local history and start a new segment");

    // A sparse returning map match must revise the outage history and the
    // inertial motion state together, rather than pulling only its own pose.
    auto returningConfig = localConfig;
    returningConfig.window_size = 40;
    returningConfig.export_current_state_prior = true;
    returningConfig.trust_high_quality_relative_factors = true;
    returningConfig.iterations_without_anchor = 1;
    returningConfig.iterations = 8;
    MapVioBackend returningBackend{returningConfig};
    MapVioBackend::Result returningResult;
    ok &= Check(ProcessSequence(&returningBackend, returningConfig, 29,
                                {0}, Sophus::SE3d(), &returningResult, &error),
                "long unmatched interval should keep a finite sparse 15-D prior");
    if(!error.empty()) std::cerr << "returning-window error: " << error << std::endl;
    const double midpointBefore = returningResult.history_states.size() > 15
        ? CameraCenterX(returningResult.history_states[15],
                        returningConfig.calibration) : 0.0;
    auto returningFrame = NextFrame(30, returningConfig.calibration);
    returningFrame.has_map_anchor = true;
    returningFrame.map_anchor = MakeAnchor(30, Sophus::SE3d());
    ok &= Check(returningBackend.Process(returningFrame, &returningResult, &error),
                "returning independent map match should optimize the whole outage");
    if(!error.empty()) std::cerr << "returning-match error: " << error << std::endl;
    const double midpointAfter = returningResult.history_states.size() > 15
        ? CameraCenterX(returningResult.history_states[15],
                        returningConfig.calibration) : 0.0;
    ok &= Check(returningResult.state_prior_valid &&
                returningResult.state_prior_information.allFinite() &&
                returningResult.state_prior_gradient.allFinite(),
                "returning match should publish the current measurement-backed 15-D marginal");
    ok &= Check(std::abs(midpointAfter - midpointBefore) > 1e-3 &&
                std::abs(returningResult.state.velocity_odom.x()) > 0.1,
                "relative map factor must revise historical poses and velocity");
    ok &= Check(!returningResult.history_states.empty() &&
                returningResult.history_states.front().odom_from_body.translation().norm() < 1e-8,
                "online marginal must preserve the original local odometry gauge");

    auto priorSlideConfig = returningConfig;
    priorSlideConfig.window_size = 3;
    MapVioBackend priorSlideBackend{priorSlideConfig};
    MapVioBackend::Result priorSlideResult;
    ok &= Check(ProcessSequence(&priorSlideBackend, priorSlideConfig, 8,
                                {0, 4, 8}, Sophus::SE3d(),
                                &priorSlideResult, &error),
                "15-D sparse marginal should remain valid after a window slide");
    if(!error.empty()) std::cerr << "sliding-prior error: " << error << std::endl;
    ok &= Check(priorSlideResult.state_prior_valid &&
                priorSlideResult.marginalized_frames > 0 &&
                priorSlideResult.history_states.size() == 9,
                "retired states and current inertial marginal must both survive sliding");

    std::cout << std::setprecision(12)
              << "synthetic drift error: VIO=" << baselineError
              << " m, map-constrained=" << anchoredError << " m"
              << " endpoint_x="
              << CameraCenterX(anchoredResult.state,
                               localConfig.calibration)
              << " costs=" << anchoredResult.initial_cost << "->"
              << anchoredResult.final_cost;
    if (!anchoredResult.history_states.empty()) {
        const auto& optimizedInitial = anchoredResult.history_states.front();
        std::cout << " initial_velocity="
                  << optimizedInitial.velocity_odom.transpose()
                  << " initial_ba=" << optimizedInitial.bias.bax << ","
                  << optimizedInitial.bias.bay << ","
                  << optimizedInitial.bias.baz;
    }
    if (!fullWindowResult.history_states.empty()) {
        const auto& fullInitial = fullWindowResult.history_states.front();
        std::cout << " full_initial_velocity="
                  << fullInitial.velocity_odom.transpose()
                  << " full_initial_ba=" << fullInitial.bias.bax << ","
                  << fullInitial.bias.bay << "," << fullInitial.bias.baz;
    }
    std::cout << " full_window_error=" << fullWindowEndpointError
              << " full_window_costs=" << fullWindowResult.initial_cost << "->"
              << fullWindowResult.final_cost << " full_window_map_rmse="
              << fullWindowResult.map_relative_rmse_m
              << " high_confidence_map_error=" << highConfidenceMapError
              << std::endl;
    std::cout << (ok ? "map_vio_backend_test: PASS" :
                  "map_vio_backend_test: FAIL") << std::endl;
    return ok ? 0 : 1;
}
