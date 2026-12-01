#include "MapVioBackend.h"
#include "CameraModels/Pinhole.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

using namespace ORB_SLAM3;

namespace {
bool Check(bool condition, const char* message) {
    if(!condition) std::cerr << "FAIL: " << message << std::endl;
    return condition;
}

MapVioBackend::Config Configuration(Pinhole* camera) {
    MapVioBackend::Config config;
    config.camera = camera;
    config.calibration = IMU::Calib(Sophus::SE3f(), 0.002f, 0.02f,
                                   0.0001f, 0.001f);
    config.window_size = 3;
    config.iterations = 1;
    config.minimum_anchor_inliers = 8;
    config.minimum_anchor_frame_gap = 1;
    config.minimum_anchor_translation_m = 0.0;
    config.minimum_anchor_rotation_rad = 0.0;
    config.export_current_state_prior = true;
    config.trust_high_quality_relative_factors = true;
    return config;
}

MapVioBackend::FrameInput Frame(uint64_t id,
                                const IMU::Calib& calibration) {
    MapVioBackend::FrameInput input;
    input.metric_ready = true;
    input.initial_state.frame_id = id;
    input.initial_state.timestamp = 0.1 * static_cast<double>(id);
    input.initial_state.velocity_odom = Eigen::Vector3d(1.0, 0.0, 0.0);
    if(id != 0) {
        input.imu_from_previous.reset(new IMU::Preintegrated(
            IMU::Bias(), calibration));
        // A real 200-Hz interval gives a full-rank 9-D inertial covariance.
        for(int sample = 0; sample < 20; ++sample)
            input.imu_from_previous->IntegrateNewMeasurement(
                Eigen::Vector3f(0.f, 0.f, IMU::GRAVITY_VALUE),
                Eigen::Vector3f::Zero(), 0.005f);
    }
    return input;
}

MapVioBackend::MapAnchor Anchor(uint64_t id, double x_shift = 0.0,
                                double yaw = 0.0) {
    MapVioBackend::MapAnchor anchor;
    anchor.camera_from_map = Sophus::SE3d(
        Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, yaw)),
        Eigen::Vector3d(0.1 * id + x_shift, 0.0, 0.0)).inverse();
    anchor.covariance = Eigen::Matrix<double, 6, 6>::Identity() * 1e-12;
    anchor.inliers = 32;
    anchor.reprojection_rmse_px = 0.45;
    anchor.source_id = "same-independent-prior-map";
    return anchor;
}

MapVioBackend::LocalObservation Bearing(uint64_t frame, uint64_t id,
                                        const Eigen::Vector3d& point,
                                        double weight, double y_error) {
    MapVioBackend::LocalObservation observation;
    observation.measurement_id = (frame << 32) | id;
    observation.landmark_id = id;
    observation.initial_point_odom = point;
    const Eigen::Vector3d camera_point =
        point - Eigen::Vector3d(0.1 * frame, 0.0, 0.0);
    observation.pixel = Eigen::Vector2d(
        300.0 * camera_point.x() / camera_point.z() + 320.0,
        300.0 * camera_point.y() / camera_point.z() + 240.0 + y_error);
    observation.inverse_variance = weight;
    return observation;
}

Eigen::Matrix<double, 6, 1> BiasVector(const IMU::Bias& bias) {
    Eigen::Matrix<double, 6, 1> vector;
    vector << bias.bwx, bias.bwy, bias.bwz, bias.bax, bias.bay, bias.baz;
    return vector;
}

bool SameState(const MapVioBackend::State& a,
                const MapVioBackend::State& b, double tolerance = 1e-10) {
    return a.frame_id == b.frame_id && a.timestamp == b.timestamp &&
        (a.odom_from_body.matrix() - b.odom_from_body.matrix()).norm() <= tolerance &&
        (a.velocity_odom - b.velocity_odom).norm() <= tolerance &&
        (BiasVector(a.bias) - BiasVector(b.bias)).norm() <= tolerance;
}

bool SameSnapshot(const MapVioBackend::Result& a,
                   const MapVioBackend::Result& b) {
    if(a.history_segment_id != b.history_segment_id ||
       a.history_states.size() != b.history_states.size() ||
       a.map_relative_factors != b.map_relative_factors ||
       a.prior_measurements != b.prior_measurements ||
       a.marginalized_frames != b.marginalized_frames ||
       !SameState(a.state, b.state) ||
       (a.state_prior_information - b.state_prior_information).norm() != 0.0 ||
       (a.state_prior_gradient - b.state_prior_gradient).norm() != 0.0)
        return false;
    for(std::size_t i = 0; i < a.history_states.size(); ++i)
        if(!SameState(a.history_states[i], b.history_states[i])) return false;
    return true;
}

bool PositiveMarginal(const MapVioBackend::Result& result) {
    if(!result.state_prior_valid ||
       !result.state_prior_information.allFinite() ||
       !result.state_prior_gradient.allFinite()) return false;
    const auto& information = result.state_prior_information;
    if((information - information.transpose()).norm() >
       1e-9 * std::max(1.0, information.norm()) ||
       information.diagonal().minCoeff() <= 0.0) return false;
    // Rotation, velocity and bias information have different physical units;
    // require positive rank after equilibration rather than imposing an
    // arbitrary unscaled minimum information on the weak measured direction.
    const Eigen::Matrix<double, 15, 1> scale =
        information.diagonal().cwiseSqrt().cwiseInverse();
    const Eigen::Matrix<double, 15, 15> normalized =
        scale.asDiagonal() * information * scale.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 15, 15>> eigen(
        0.5 * (normalized + normalized.transpose()));
    return eigen.info() == Eigen::Success && eigen.eigenvalues().allFinite() &&
        eigen.eigenvalues().minCoeff() > 0.0;
}

bool NonIncreasingCost(const MapVioBackend::Result& result) {
    const double tolerance = 1e-6 * (1.0 + result.initial_cost);
    return std::isfinite(result.initial_cost) &&
        std::isfinite(result.final_cost) &&
        std::isfinite(result.initial_raw_cost) &&
        std::isfinite(result.final_raw_cost) &&
        result.final_cost <= result.initial_cost + tolerance;
}

MapVioBackend::State RawImuPrediction(
    const MapVioBackend::State& previous,
    const MapVioBackend::FrameInput& input,
    const Eigen::Vector3d& gravity) {
    // This physical reference prediction does not inspect g2o, its proposed
    // step, or any map pose. The zero-step recovery must consume this actual
    // interval rather than drop the frame or install an artificial pose.
    IMU::Preintegrated integration(input.imu_from_previous.get());
    integration.SetNewBias(previous.bias);
    integration.Reintegrate();
    const double dt = integration.dT;
    const Eigen::Matrix3d rotation = previous.odom_from_body.rotationMatrix();
    MapVioBackend::State prediction = input.initial_state;
    prediction.odom_from_body = Sophus::SE3d(
        Sophus::SO3d::fitToSO3(rotation *
            integration.GetDeltaRotation(previous.bias).cast<double>()),
        previous.odom_from_body.translation() + previous.velocity_odom * dt +
            0.5 * gravity * dt * dt + rotation *
            integration.GetDeltaPosition(previous.bias).cast<double>());
    prediction.velocity_odom = previous.velocity_odom + gravity * dt +
        rotation * integration.GetDeltaVelocity(previous.bias).cast<double>();
    prediction.bias = previous.bias;
    return prediction;
}

struct Fixture {
    const char* name;
    double velocity_sigma;
    double y_error;
    double anchor_shift;
    double huber_delta;
    uint64_t recovery_frame;
    bool zero_step;
    bool keep_good_point;
};

bool RunFixture(Pinhole* camera, const Fixture& fixture) {
    auto config = Configuration(camera);
    config.initial_velocity_sigma_mps = fixture.velocity_sigma;
    config.visual_huber_delta = fixture.huber_delta;
    MapVioBackend backend(config);
    MapVioBackend::Result result;
    std::string error;
    uint64_t segment = MapVioBackend::kInvalidId;
    bool ok = true;
    bool recovered = false;
    const Eigen::Vector3d bad_point(0.5, 0.2, 5.0);
    const Eigen::Vector3d good_point(-0.3, 0.4, 4.0);

    for(uint64_t id = 0; id <= 6; ++id) {
        auto input = Frame(id, config.calibration);
        if(id <= 1) {
            input.has_map_anchor = true;
            input.map_anchor = Anchor(id, id == 1 ? fixture.anchor_shift : 0.0);
            input.local_observations.push_back(Bearing(
                id, 77, bad_point, id == 0 ? 1e4 : 1.0,
                id == 1 ? fixture.y_error : 0.0));
            if(fixture.keep_good_point)
                input.local_observations.push_back(Bearing(
                    id, 88, good_point, 1.0, 0.0));
        }
        const MapVioBackend::Result before = result;
        if(!backend.Process(input, &result, &error)) {
            std::cerr << fixture.name << " frame=" << id
                      << " error=" << error << std::endl;
            return Check(false, "fixed finite-uphill sequence must process every frame");
        }
        if(id == 0) segment = result.history_segment_id;
        if(result.final_reclassified_local_observations > 0)
            std::cout << fixture.name << " final-mask frame=" << id
                      << " excluded=" << result.final_reclassified_local_observations
                      << " passes=" << result.final_reclassification_passes
                      << std::endl;
        ok &= Check(result.local_valid && result.state.frame_id == id &&
                    result.history_segment_id == segment &&
                    result.history_states.size() == id + 1,
                    "recovery must retain the segment and every accepted local frame");
        ok &= Check(NonIncreasingCost(result),
                    "recovery must use the unchanged robust-cost acceptance tolerance");
        if(id > 0) {
            ok &= Check(PositiveMarginal(result),
                        "each accepted interval must retain a positive undamped 15-D marginal");
            ok &= Check(result.map_relative_factors == 1 &&
                        result.rejected_map_anchors == 0,
                        "finite uphill recovery must retain its independent relative-anchor chain");
        }

        if(id == fixture.recovery_frame) {
            recovered = result.optimization_fallback;
            ok &= Check(recovered &&
                        result.optimization_step_scale >= 0.0 &&
                        result.optimization_step_scale < 1.0,
                        "the fixed natural uphill proposal must exercise recovery");
            ok &= Check(fixture.zero_step
                            ? result.optimization_step_scale == 0.0
                            : result.optimization_step_scale > 0.0,
                        "fixed fixtures must cover both shortened and zero-step recovery");
            ok &= Check(result.state_prior_gradient.norm() > 1e-5,
                        "finite or zero pose steps must preserve the real nonzero marginal gradient");
            if(fixture.zero_step) {
                const auto prediction = RawImuPrediction(
                    before.state, input, config.gravity_odom);
                ok &= Check(SameState(result.state, prediction),
                            "zero-step recovery must retain the actual raw-IMU predicted state");
                for(std::size_t i = 0; i < before.history_states.size(); ++i)
                    ok &= Check(SameState(before.history_states[i],
                                          result.history_states[i]),
                                "zero-step recovery must preserve all old state estimates");
                ok &= Check(result.final_cost == result.initial_cost &&
                            result.final_raw_cost == result.initial_raw_cost,
                            "zero-step recovery must compare the same final active measurements");
            }
            if(fixture.keep_good_point) {
                ok &= Check(result.local_visual_factors == 2 &&
                            result.window_landmarks.size() == 1 &&
                            result.window_landmarks.front().landmark_id == 88,
                            "recovery must preserve the valid translated point while excluding the false bearing");
                for(const auto& state : result.window_states) {
                    const Eigen::Vector3d camera_point =
                        (state.odom_from_body *
                         config.calibration.mTbc.cast<double>()).inverse() *
                        result.window_landmarks.front().point_odom;
                    ok &= Check(camera_point.allFinite() && camera_point.z() > 0.0,
                                "retained multiview evidence must keep positive physical depth");
                }
            } else {
                ok &= Check(result.local_visual_factors == 0 &&
                            result.window_landmarks.empty(),
                            "recovery must not invent depth for the rejected point");
            }
            std::cout << fixture.name << " frame=" << id
                      << " alpha=" << result.optimization_step_scale
                      << " robust=" << result.initial_cost << "->"
                      << result.final_cost
                      << " gradient=" << result.state_prior_gradient.norm()
                      << " pixels=" << result.local_visual_factors << std::endl;
        }

        if(id >= 3) {
            const std::size_t retired_intervals = id - 2;
            // The false bearing is rank-invalid after the outlier pass.
            // Only the translated good point contributes retired pixels:
            // one from frame 0, then one from frame 1 on the next slide.
            const std::size_t retired_pixels = fixture.keep_good_point
                ? std::min<std::size_t>(2, retired_intervals) : 0;
            const std::size_t expected_prior_sources =
                3 + 3 * retired_intervals + retired_pixels;
            ok &= Check(result.window_states.size() == config.window_size &&
                        result.marginalized_frames == retired_intervals &&
                        result.prior_measurements == expected_prior_sources,
                        "sliding must retire each real IMU/pixel source once without a recovery pose prior");
            const std::size_t retained_pixels = fixture.keep_good_point
                ? 2 - retired_pixels : 0;
            ok &= Check(result.prior_measurements +
                        3 * (result.window_states.size() - 1) +
                        retained_pixels + result.map_relative_factors ==
                        3 + 3 * id + (fixture.keep_good_point ? 2 : 0) + 1,
                        "retired and retained source counts must cover each accepted measurement once");
            std::cout << fixture.name << " ledger frame=" << id
                      << " prior_sources=" << result.prior_measurements
                      << " expected=" << expected_prior_sources << std::endl;
        }

        if(id == fixture.recovery_frame && !fixture.keep_good_point) {
            // An uphill fallback does not relax invalid-input or nonfinite
            // objective guards. Both attempts must leave the recovered
            // segment intact, and the next correct interval must still work.
            const MapVioBackend::Result before_rejection = result;
            auto bad_interval = Frame(id + 1, config.calibration);
            bad_interval.initial_state.timestamp += 0.01;
            ok &= Check(!backend.Process(bad_interval, &result, &error),
                        "recovery must still reject a mismatched raw-IMU timestamp interval");
            MapVioBackend::Result after_rejection;
            ok &= Check(backend.Snapshot(&after_rejection) &&
                        SameSnapshot(before_rejection, result) &&
                        SameSnapshot(before_rejection, after_rejection),
                        "invalid interval must preserve the recovered anchor chain and marginal");
            auto nonfinite_objective = Frame(id + 1, config.calibration);
            auto huge_pixel = Bearing(id + 1, 77, bad_point, 1.0, 0.0);
            huge_pixel.pixel = Eigen::Vector2d(1e200, 1e200);
            nonfinite_objective.local_observations.push_back(huge_pixel);
            nonfinite_objective.has_map_anchor = true;
            nonfinite_objective.map_anchor = Anchor(id + 1);
            ok &= Check(!backend.Process(nonfinite_objective, &result, &error),
                        "finite cost recovery must not accept a nonfinite visual objective");
            ok &= Check(backend.Snapshot(&after_rejection) &&
                        SameSnapshot(before_rejection, result) &&
                        SameSnapshot(before_rejection, after_rejection),
                        "nonfinite solve rejection must leave the complete recovered state unchanged");
        }
    }
    ok &= Check(recovered,
                "test fixture must not silently stop exercising finite-uphill recovery");
    return ok;
}
bool RunStartupControl(Pinhole* camera) {
    auto config = Configuration(camera);
    config.window_size = 8;
    config.iterations = 8;
    config.control_startup_steps = true;
    config.startup_maximum_translation_step_m = 0.003;
    config.startup_maximum_rotation_step_rad = 0.002;
    config.startup_minimum_multiview_landmarks = 4;
    config.startup_minimum_mature_frames = 3;
    MapVioBackend backend(config);
    MapVioBackend::Result result;
    std::string error;
    bool ok = true, limited = false, pure_startup_step = false;
    for(uint64_t id = 0; id <= 6; ++id) {
        auto input = Frame(id, config.calibration);
        input.inertial_initialization_complete = id >= 3;
        input.has_map_anchor = true;
        input.map_anchor = Anchor(id, 0.025 * id, 0.003 * id);
        input.map_anchor.covariance = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4;
        for(uint64_t point = 0; point < 8; ++point)
            input.local_observations.push_back(Bearing(id, 100 + point,
                Eigen::Vector3d(-0.8 + 0.25 * point,
                                -0.5 + 0.3 * (point % 4), 4.0 + 0.25 * (point % 3)),
                1.0, 0.0));
        const auto before = result;
        const auto prediction = id > 0
            ? RawImuPrediction(before.state, input, config.gravity_odom) : input.initial_state;
        if(!backend.Process(input, &result, &error)) {
            std::cerr << "startup frame=" << id << " error=" << error << std::endl;
            return Check(false, "measurement-backed startup sequence must process every frame");
        }
        ok &= Check(NonIncreasingCost(result), "startup step retains the actual non-increasing objective");
        ok &= Check(result.history_states.size() == id + 1 && result.imu_factors == id &&
                    result.map_relative_factors == id && result.prior_measurements == 0 &&
                    result.rejected_map_anchors == 0,
                    "startup control preserves all real IMU/relative-anchor sources without a new pose prior");
        if(id > 0) {
            ok &= Check(PositiveMarginal(result), "startup recomputes a positive physical 15-D marginal");
            ok &= Check(result.startup_multiview_landmarks >= 4,
                        "startup maturity uses real observable multiview pixel support");
        }
        if(id < 5) {
            ok &= Check(result.startup_control_active,
                        "startup control remains active until native maturity is sustained");
            for(const auto& state : result.window_states) {
                const MapVioBackend::State* checkpoint = &prediction;
                for(const auto& old : before.window_states)
                    if(old.frame_id == state.frame_id) checkpoint = &old;
                const double translation = (state.odom_from_body.translation() -
                    checkpoint->odom_from_body.translation()).norm();
                const double rotation = (checkpoint->odom_from_body.so3().inverse() *
                    state.odom_from_body.so3()).log().norm();
                ok &= Check(translation <= result.startup_translation_limit_m + 1e-9 &&
                            rotation <= result.startup_rotation_limit_rad + 1e-9,
                            "startup bounds every window pose relative to its real solve checkpoint");
            }
            limited |= result.startup_step_limited;
            pure_startup_step |= result.startup_step_limited && !result.optimization_fallback;
        } else {
            ok &= Check(!result.startup_control_active && !result.startup_step_limited,
                        "mature native BA with enough multiview support releases the trust region");
        }
        std::cout << "startup frame=" << id << " active=" << result.startup_control_active
                  << " limited=" << result.startup_step_limited
                  << " alpha=" << result.optimization_step_scale
                  << " multiview=" << result.startup_multiview_landmarks << std::endl;
        if(id == 2) {
            const auto checkpoint = result;
            auto invalid = Frame(3, config.calibration);
            invalid.initial_state.timestamp += 0.01;
            ok &= Check(!backend.Process(invalid, &result, &error),
                        "startup control does not relax raw-IMU interval validation");
            MapVioBackend::Result snapshot;
            ok &= Check(backend.Snapshot(&snapshot) && SameSnapshot(checkpoint, result) &&
                        SameSnapshot(checkpoint, snapshot),
                        "failed startup transaction preserves state, anchor chain and H/g");
        }
    }
    ok &= Check(limited && pure_startup_step,
                "fixture exercises a bounded descending step distinct from cost recovery");
    auto invalid_config = config;
    invalid_config.startup_maximum_translation_step_m = std::numeric_limits<double>::quiet_NaN();
    MapVioBackend invalid_backend(invalid_config);
    MapVioBackend::Result invalid_result;
    ok &= Check(!invalid_backend.Process(Frame(0, config.calibration), &invalid_result, &error),
                "nonfinite enabled startup configuration is rejected");
    return ok;
}
} // namespace

int main() {
    Pinhole camera({300.f, 300.f, 320.f, 240.f});
    std::cout << std::setprecision(12);
    bool ok = true;
    // Fixed measurements found through bounded deterministic disturbance
    // probing; no production hook, solver injection, or run-time sweep.
    ok &= RunFixture(&camera, {"shortened-step", 0.001, 10.0, 0.0,
                              2.44774683068, 1, false, false});
    ok &= RunFixture(&camera, {"zero-step", 0.5, 300.0, 0.01,
                              100.0, 2, true, false});
    ok &= RunFixture(&camera, {"retained-multiview", 0.001, 10.0, 0.0,
                              2.44774683068, 1, false, true});
    ok &= RunStartupControl(&camera);
    std::cout << (ok ? "map_vio_cost_recovery_test: PASS" :
                      "map_vio_cost_recovery_test: FAIL") << std::endl;
    return ok ? 0 : 1;
}
