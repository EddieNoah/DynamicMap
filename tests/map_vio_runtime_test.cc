#include "MapVioBackend.h"
#include "CameraModels/Pinhole.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace ORB_SLAM3;
namespace {
void Require(bool value, const std::string& message) {
    if(!value) throw std::runtime_error(message);
}
struct RedirectErrors {
    std::streambuf* previous;
    explicit RedirectErrors(std::ostringstream& output) : previous(std::cerr.rdbuf(output.rdbuf())) {}
    ~RedirectErrors() { std::cerr.rdbuf(previous); }
};
MapVioBackend::FrameInput Input(uint64_t id, const MapVioBackend::Config& config) {
    MapVioBackend::FrameInput input;
    input.metric_ready = true;
    input.initial_state.frame_id = id;
    input.initial_state.timestamp = 0.05 * id;
    input.initial_state.odom_from_body = Sophus::SE3d(
        Sophus::SO3d(), Eigen::Vector3d(0.05 * id, 0, 0));
    input.initial_state.velocity_odom = Eigen::Vector3d(1, 0, 0);
    if(id) {
        input.imu_from_previous.reset(new IMU::Preintegrated(IMU::Bias(), config.calibration));
        for(int sample = 0; sample < 10; ++sample)
            input.imu_from_previous->IntegrateNewMeasurement(
                Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE), Eigen::Vector3f::Zero(), .005f);
    }
    for(uint64_t point = 0; point < 12; ++point) {
        MapVioBackend::LocalObservation o;
        o.landmark_id = point;
        o.measurement_id = (id << 32) | point;
        o.initial_point_odom = Eigen::Vector3d(1 + .4 * (point % 4),
                                              -.4 + .4 * (point / 4), 5 + .1 * point);
        const Eigen::Vector3d p = input.initial_state.odom_from_body.inverse() * o.initial_point_odom;
        o.pixel = Eigen::Vector2d(300*p.x()/p.z()+320, 300*p.y()/p.z()+240);
        // Exercise classification on one fixed raw source without changing
        // other pixels or choosing a mask based on either implementation.
        if(id == 17 && point == 0) o.pixel.x() += 30;
        input.local_observations.push_back(o);
    }
    if(id % 11 == 0) {
        input.has_map_anchor = true;
        input.map_anchor.camera_from_map = input.initial_state.odom_from_body.inverse();
        input.map_anchor.covariance = Eigen::Matrix<double,6,6>::Identity() * .01;
        input.map_anchor.inliers = 40;
        input.map_anchor.reprojection_rmse_px = .5;
    }
    return input;
}
}
int main() {
    try {
        Pinhole camera({300, 300, 320, 240});
        MapVioBackend::Config config;
        config.camera = &camera;
        config.calibration = IMU::Calib(Sophus::SE3f(), .002f, .02f, .0001f, .001f);
        config.window_size = 18;
        config.maximum_landmarks = 16;
        config.maximum_active_anchors = 3;
        config.minimum_anchor_frame_gap = 1;
        config.minimum_anchor_translation_m = 0;
        config.minimum_anchor_rotation_rad = 0;
        config.iterations = 2;
        config.export_current_state_prior = true;
        auto fresh_config = config;
        fresh_config.incremental_graph = false;
        MapVioBackend cached(config), fresh(fresh_config);
        MapVioBackend::Result a, b;
        std::string error;
        double cached_ms = 0, fresh_ms = 0, max_pose = 0, max_hessian = 0;
        std::size_t reused = 0;
        setenv("ROOM_MAPPING_ONLINE_MAP_VIO_DEBUG", "0", 1);
        std::ostringstream quiet;
      {
        RedirectErrors redirect(quiet);
        for(uint64_t id = 0; id < 70; ++id) {
            const auto input = Input(id, config);
            Require(cached.Process(input, &a, &error, false), "cached solve: " + error);
            Require(fresh.Process(input, &b, &error, false), "fresh solve: " + error);
            max_pose = std::max(max_pose, (a.state.odom_from_body.matrix()-b.state.odom_from_body.matrix()).norm());
            max_hessian = std::max(max_hessian, (a.state_prior_information-b.state_prior_information).norm() /
                std::max(1.0, b.state_prior_information.norm()));
            Require(a.prior_measurements == b.prior_measurements &&
                    a.prior_dimension == b.prior_dimension && a.imu_factors == b.imu_factors &&
                    a.local_visual_factors == b.local_visual_factors &&
                    a.map_relative_factors == b.map_relative_factors &&
                    a.marginalized_frames == b.marginalized_frames,
                    "cache changed raw source, marginal or final-mask counts");
            Require((a.state_prior_gradient-b.state_prior_gradient).norm() <
                    1e-5 * std::max(1.0, b.state_prior_information.norm()), "cache changed marginal gradient");
            cached_ms += a.solve_time_ms; fresh_ms += b.solve_time_ms;
            reused += a.graph_reused_factors;
        }
      }
        Require(quiet.str().empty(), "debug=0 still emitted backend diagnostics");
        std::cout << "cache check pose=" << max_pose << " relative_H=" << max_hessian
                  << " reused=" << reused << '\n';
        // g2o sorts active edges by insertion id. Reuse keeps physical
        // identities but retired/reopened factors can acquire a different
        // insertion order. The ill-conditioned IMU Hessian is more sensitive
        // than pose/masks: allow 0.03% while keeping poses within 1e-5 and
        // requiring identical source counts and final masks above.
        Require(max_pose < 1e-5 && max_hessian < 3e-4 && reused > 100, "cache numerical equivalence failed");
        // Invalid input and a failed Append must preserve the entire accepted
        // result and permit a retry, even after the scratch graph was moved.
        const auto checkpoint = a.state.odom_from_body.matrix();
        auto malformed = Input(70, config);
        malformed.local_observations.push_back(malformed.local_observations[0]);
        malformed.local_observations.back().pixel.x() += 10;
        Require(!cached.Process(malformed, &a, &error, false), "conflicting raw pixel must reject");
        Require(cached.Snapshot(&a, false) && a.state.frame_id == 69 &&
                (checkpoint-a.state.odom_from_body.matrix()).norm() == 0, "rejection mutated accepted state");
        Require(cached.Process(Input(70, config), &a, &error, false), "retry after scratch rollback: " + error);

        config.solve_interval = 3;
        MapVioBackend scheduled(config);
        std::size_t deferred = 0, solved = 0;
        for(uint64_t id = 0; id < 69; ++id) {
            Require(scheduled.Process(Input(id, config), &a, &error, false), "scheduled solve: " + error);
            if(a.optimization_performed) {
                ++solved;
                Require(a.pending_frames == 0 && a.window_states.size() <= config.window_size,
                        "scheduled solve failed to slide every excess frame");
            } else {
                ++deferred;
                Require(!a.state_prior_valid && a.pending_frames > 0 && a.pending_frames < config.solve_interval,
                        "deferred frame exported a stale Gaussian prior");
            }
            if(id % 11 == 0) Require(a.optimization_performed, "new anchor did not trigger immediate solve");
        }
        Require(scheduled.Flush(&a, &error, true), "scan-end flush: " + error);
        Require(deferred > 20 && solved < 50 && a.pending_frames == 0 && a.state_prior_valid &&
                a.history_states.size() == 69 && a.window_states.size() == config.window_size &&
                a.marginalized_frames == 69-config.window_size,
                "deferred observations/history did not reach final solved window");
        for(uint64_t id = 0; id < 69; ++id)
            Require(a.history_states[id].frame_id == id, "scheduled archive lost a frame identity");
        std::cout << "cached_ms=" << cached_ms << " fresh_ms=" << fresh_ms
                  << " max_pose_difference=" << max_pose << " relative_H_difference=" << max_hessian
                  << " reused_factors=" << reused << " deferred=" << deferred << " solves=" << solved << '\n';
        std::cout << "map_vio_runtime_test: PASS\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "map_vio_runtime_test: " << error.what() << '\n';
        return 1;
    }
}
