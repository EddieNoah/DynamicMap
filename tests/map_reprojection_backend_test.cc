#include "MapVioBackend.h"
#include "CameraModels/Pinhole.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ORB_SLAM3;
namespace {
void Require(bool value, const std::string& message) {
    if(!value) throw std::runtime_error(message);
}
MapVioBackend::FrameInput Input(uint64_t id, const MapVioBackend::Config& config,
                              const Sophus::SE3d& odom_from_map, bool with_map) {
    MapVioBackend::FrameInput input;
    input.metric_ready = true;
    input.initial_state.frame_id = id;
    input.initial_state.timestamp = .05 * id;
    const Sophus::SE3d truth(Sophus::SO3d(), Eigen::Vector3d(.05*id, 0, 0));
    input.initial_state.odom_from_body = truth;
    input.initial_state.velocity_odom = Eigen::Vector3d(1.18, 0, 0);
    if(id) {
        input.imu_from_previous.reset(new IMU::Preintegrated(IMU::Bias(), config.calibration));
        for(int sample = 0; sample < 10; ++sample)
            input.imu_from_previous->IntegrateNewMeasurement(
                Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE), Eigen::Vector3f::Zero(), .005f);
    }
    if(!with_map || (id >= 35 && id < 50)) return input;
    input.has_map_anchor = true;
    input.map_anchor.source_id = "fixed-metric-reference";
    input.map_anchor.camera_from_map = (truth * config.calibration.mTbc.cast<double>()).inverse() * odom_from_map;
    input.map_anchor.covariance = Eigen::Matrix<double,6,6>::Identity() * .01;
    input.map_anchor.inliers = 30;
    input.map_anchor.reprojection_rmse_px = .5;
    for(int feature = 0; feature < 30; ++feature) {
        const Eigen::Vector3d local_point(-.8 + .45*(feature%6), -.5 + .3*(feature/6), 4+.2*(feature%5));
        GlobalMapObservation observation;
        observation.world_point = (odom_from_map.inverse() * local_point).cast<float>();
        const Eigen::Vector3d camera_point = (truth * config.calibration.mTbc.cast<double>()).inverse() * local_point;
        observation.pixel = config.camera->project(camera_point).cast<float>();
        observation.information_weight = 4;
        observation.position_sigma_m = .005f;
        observation.query_feature_index = observation.feature_index = feature;
        if(id == 10 && feature == 0) observation.pixel.x() += 120;
        input.map_anchor.observations.push_back(observation);
        // The same image feature must contribute once, even when its local
        // point has a deliberately inaccurate depth estimate.
        MapVioBackend::LocalObservation duplicate;
        duplicate.measurement_id = (id << 32) | feature;
        duplicate.landmark_id = feature;
        duplicate.pixel = observation.pixel.cast<double>();
        duplicate.initial_point_odom = local_point * 1.4;
        input.local_observations.push_back(duplicate);
    }
    // After initialization, a derived PnP pose cannot pull the VI graph:
    // only its unchanged raw pixels are used.
    if(id > 0) input.map_anchor.camera_from_map.translation().x() += 8;
    return input;
}
}
int main() {
    try {
        setenv("ROOM_MAPPING_ONLINE_MAP_VIO_DEBUG", "0", 1);
        Pinhole camera({350, 350, 320, 240});
        MapVioBackend::Config config;
        config.camera = &camera;
        config.calibration = IMU::Calib(Sophus::SE3f(
            Sophus::SO3f::exp(Eigen::Vector3f(.02f, -.03f, .01f)),
            Eigen::Vector3f(.08f, -.02f, .03f)), .002f, .02f, .0001f, .001f);
        config.window_size = 6;
        config.iterations = 6;
        config.export_current_state_prior = true;
        const Sophus::SE3d relation(Sophus::SO3d::exp(Eigen::Vector3d(.1, -.08, .45)),
                                   Eigen::Vector3d(2, -1, .4));
        const Sophus::SE3d alternate(Sophus::SO3d::exp(Eigen::Vector3d(-.12, .2, -.3)),
                                    Eigen::Vector3d(-3, .7, 1.2));
        MapVioBackend mapped(config), gauge_changed(config), inertial_only(config);
        MapVioBackend::Result a, b, c;
        std::string error;
        double max_gauge_error = 0;
        for(uint64_t id = 0; id < 65; ++id) {
            Require(mapped.Process(Input(id, config, relation, true), &a, &error, false), "map solve: " + error);
            Require(gauge_changed.Process(Input(id, config, alternate, true), &b, &error, false), "gauge solve: " + error);
            Require(inertial_only.Process(Input(id, config, relation, false), &c, &error, false), "IMU solve: " + error);
            max_gauge_error = std::max(max_gauge_error,
                (a.state.odom_from_body.matrix() - b.state.odom_from_body.matrix()).norm());
            Require(a.map_alignment_valid && a.map_relative_factors == 0 && a.local_visual_factors == 0,
                    "pixels must replace duplicate local/derived PnP factors");
            if(id < 35 || id >= 50) Require(a.duplicate_observations == 30, "map/local duplicate source counted twice");
            if(id == 10) {
                Require(a.rejected_map_reprojections >= 1 && a.current_map_reprojection_inliers == 29,
                        "map pixel outlier was not excluded from final active mask");
                const auto& observations = a.window_map_observations.back().observations;
                for(const auto& observation : observations)
                    Require(observation.feature_index != 0, "rejected pixel was exported to native BA");
            }
            if(id == 45) Require(a.map_reprojection_factors == 0 && a.prior_measurements > 100 &&
                                  a.map_alignment_valid && a.state_prior_valid,
                                  "sliding or missing matches discarded map-backed Schur information");
            if(id == 25) {
                const auto sources = a.prior_measurements;
                const auto dimension = a.prior_dimension;
                Require(mapped.Reseed(a.window_states, a.window_landmarks, &error), "same-world reseed: " + error);
                Require(mapped.Snapshot(&a, false) && a.prior_measurements == sources &&
                        a.prior_dimension == dimension && a.map_alignment_valid && a.history_segment_id == 0,
                        "same-world native correction reset measurement history");
            }
        }
        const Eigen::Vector3d truth(3.2, 0, 0);
        const double mapped_error = (a.state.odom_from_body.translation() - truth).norm();
        const double imu_error = (c.state.odom_from_body.translation() - truth).norm();
        std::cout << "map_error_m=" << mapped_error << " imu_error_m=" << imu_error
                  << " gauge_difference=" << max_gauge_error << " prior_sources=" << a.prior_measurements << '\n';
        Require(mapped_error < .035 && imu_error > .5 && mapped_error < imu_error*.1,
                "trusted raw pixels did not correct metric inertial drift");
        Require(max_gauge_error < 2e-4, "map coordinate representation changed local trajectory");
        const auto checkpoint = a.state.odom_from_body.matrix().eval();
        auto malformed = Input(65, config, relation, true);
        malformed.map_anchor.observations.push_back(malformed.map_anchor.observations.front());
        malformed.map_anchor.observations.back().pixel.y() += 5;
        Require(!mapped.Process(malformed, &a, &error), "conflicting map source must reject transaction");
        Require(mapped.Snapshot(&a, false) && a.state.frame_id == 64 &&
                (checkpoint - a.state.odom_from_body.matrix()).norm() == 0,
                "bad pixel mutated complete accepted backend");
        auto foreign = Input(65, config, relation, true);
        foreign.map_anchor.source_id = "unrelated-map";
        Require(!mapped.Process(foreign, &a, &error), "unrelated map worlds were mixed");
        Require(mapped.Process(Input(65, config, relation, true), &a, &error), "retry: " + error);
        mapped.Reset();
        Require(!mapped.Snapshot(&a), "genuine reset retained old coordinate constraints");
        Require(mapped.Process(Input(0, config, alternate, true), &a, &error) &&
                a.history_segment_id == 1 && a.history_states.size() == 1,
                "fresh world did not start a separate measurement segment");
        std::cout << "map_reprojection_backend_test: PASS\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "map_reprojection_backend_test: " << error.what() << '\n';
        return 1;
    }
}
