#include "FixedScaleImuInitializer.h"
#include "Frame.h"
#include "G2oTypes.h"
#include "KeyFrame.h"
#include "Map.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>

using namespace ORB_SLAM3;
namespace {
bool Check(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

struct SyntheticWindow {
    Map map{0};
    IMU::Calib calibration{Sophus::SE3f(
        Eigen::AngleAxisf(0.08f, Eigen::Vector3f::UnitY()).toRotationMatrix(),
        Eigen::Vector3f(0.05f, -0.03f, 0.015f)),
        0.002f, 0.02f, 0.0001f, 0.001f};
    IMU::Bias truth{0.08f, -0.06f, 0.04f, 0.007f, -0.006f, 0.004f};
    Eigen::Vector3d gravity = Eigen::AngleAxisd(0.29, Eigen::Vector3d(1, -0.7, 0).normalized()) *
        Eigen::Vector3d(0, 0, -IMU::GRAVITY_VALUE);
    std::vector<std::unique_ptr<KeyFrame>> keyframes;
    std::vector<std::unique_ptr<IMU::Preintegrated>> integrations;
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> velocities;
    std::vector<Sophus::SE3f, Eigen::aligned_allocator<Sophus::SE3f>> camera_poses;

    ~SyntheticWindow() {
        for (auto& keyframe : keyframes) map.EraseKeyFrame(keyframe.get());
    }
    void AddFrame(double time, const Eigen::Matrix3d& rotation,
                  const Eigen::Vector3d& position, const Eigen::Vector3d& velocity,
                  IMU::Preintegrated* integration) {
        Frame frame;
        frame.mnId = keyframes.size();
        frame.mTimeStamp = time;
        frame.mbf = 0; frame.mb = 0; frame.mThDepth = 0; frame.N = 0;
        frame.mnScaleLevels = 1; frame.mfScaleFactor = 1; frame.mfLogScaleFactor = 0;
        frame.Nleft = -1; frame.Nright = -1;
        frame.mpCamera = nullptr; frame.mpCamera2 = nullptr;
        frame.mpORBvocabulary = nullptr; frame.mnDataset = 0;
        frame.mK_.setIdentity();
        frame.mImuCalib = calibration;
        frame.mpImuPreintegrated = integration;
        // Poses are camera measurements; the initializer must recover body
        // positions using the actual fixed metric camera-to-IMU lever arm.
        frame.SetPose((Sophus::SE3f(rotation.cast<float>(), position.cast<float>()) *
                       calibration.mTbc).inverse());
        frame.SetVelocity(Eigen::Vector3f(3, -2, 1)); // deliberately incorrect live value
        std::unique_ptr<KeyFrame> keyframe(new KeyFrame(frame, &map, nullptr));
        keyframe->SetNewBias(IMU::Bias(0.01f, 0.02f, 0.03f, 0.001f, 0.002f, 0.003f));
        if (!keyframes.empty()) {
            keyframe->mPrevKF = keyframes.back().get();
            keyframes.back()->mNextKF = keyframe.get();
        }
        velocities.push_back(velocity);
        camera_poses.push_back(frame.GetPose());
        map.AddKeyFrame(keyframe.get());
        keyframes.push_back(std::move(keyframe));
    }
    void Build(bool constant_velocity = false) {
        if (constant_velocity) truth = IMU::Bias();
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d position(0.3, -0.2, 1.0), velocity(0.7, -0.25, 0.12);
        AddFrame(0.0, rotation, position, velocity, nullptr);
        for (int link = 0; link < 20; ++link) {
            std::unique_ptr<IMU::Preintegrated> observed(new IMU::Preintegrated(IMU::Bias(), calibration));
            IMU::Preintegrated ideal(truth, calibration);
            for (int k = 0; k < 50; ++k) {
                const double t = 0.25 * link + 0.005 * k;
                Eigen::Vector3f acceleration, angular;
                if (constant_velocity) {
                    acceleration = (-gravity).cast<float>();
                    angular.setZero();
                } else {
                    // Rotate a bounded world acceleration into the body
                    // frame. Keeping a near-gravity acceleration fixed in a
                    // rotating body would create an unrealistic rapid flight
                    // and correctly trip the production velocity gate.
                    const Eigen::Vector3d acceleration_world(
                        0.6 * std::sin(1.1 * t),
                        0.4 * std::cos(0.7 * t),
                        0.3 * std::sin(0.6 * t));
                    const Eigen::Matrix3d body_rotation = rotation *
                        ideal.GetDeltaRotation(truth).cast<double>();
                    acceleration = (body_rotation.transpose() *
                                    (acceleration_world - gravity)).cast<float>();
                    angular = Eigen::Vector3f(0.25 * std::sin(0.8 * t) + 0.10,
                        0.3 * std::cos(0.6 * t), 0.15 + 0.08 * std::sin(t));
                    acceleration += Eigen::Vector3f(truth.bax, truth.bay, truth.baz);
                    angular += Eigen::Vector3f(truth.bwx, truth.bwy, truth.bwz);
                }
                observed->IntegrateNewMeasurement(acceleration, angular, 0.005f);
                ideal.IntegrateNewMeasurement(acceleration, angular, 0.005f);
            }
            const double dt = ideal.dT;
            position += velocity * dt + 0.5 * gravity * dt * dt +
                        rotation * ideal.GetDeltaPosition(truth).cast<double>();
            velocity += gravity * dt + rotation * ideal.GetDeltaVelocity(truth).cast<double>();
            rotation = rotation * ideal.GetDeltaRotation(truth).cast<double>();
            rotation = Eigen::Quaterniond(rotation).normalized().toRotationMatrix();
            integrations.push_back(std::move(observed));
            AddFrame(0.25 * (link + 1), rotation, position, velocity, integrations.back().get());
        }
    }
};

bool Preserved(const SyntheticWindow& window,
               const std::vector<IMU::Bias>& integrated_biases) {
    bool ok = true;
    for (std::size_t i = 0; i < window.keyframes.size(); ++i) {
        KeyFrame* keyframe = window.keyframes[i].get();
        ok &= (keyframe->GetPose().matrix() - window.camera_poses[i].matrix()).norm() < 1e-6;
        ok &= (keyframe->GetVelocity() - Eigen::Vector3f(3, -2, 1)).norm() < 1e-6;
        ok &= (keyframe->GetAccBias() - Eigen::Vector3f(.01f, .02f, .03f)).norm() < 1e-6;
        ok &= (keyframe->GetGyroBias() - Eigen::Vector3f(.001f, .002f, .003f)).norm() < 1e-6;
    }
    for (std::size_t i = 0; i < window.integrations.size(); ++i) {
        const auto bias = window.integrations[i]->GetUpdatedBias();
        const auto original = integrated_biases[i];
        ok &= bias.bax == original.bax && bias.bay == original.bay && bias.baz == original.baz &&
              bias.bwx == original.bwx && bias.bwy == original.bwy && bias.bwz == original.bwz;
    }
    return ok;
}

bool SolveLocked(Map* map, const FixedScaleImuInitializer::Config& config,
                 FixedScaleImuInitializer::Result* candidate,
                 FixedScaleImuInitializer::Report* report, std::string* error) {
    std::lock_guard<std::mutex> lock(map->mMutexMapUpdate);
    return FixedScaleImuInitializer::Solve(map, config, candidate, report, error);
}

class InspectableInertialEdge : public EdgeInertialGS {
public:
    explicit InspectableInertialEdge(IMU::Preintegrated* integration)
        : EdgeInertialGS(integration) {}
    Eigen::MatrixXd Jacobian(int vertex) const { return _jacobianOplus[vertex]; }
};

bool CheckInitializerJacobians(SyntheticWindow& window) {
    VertexPose first(window.keyframes[0].get()), second(window.keyframes[1].get());
    VertexVelocity first_velocity, second_velocity;
    first_velocity.setEstimate(window.velocities[0]);
    second_velocity.setEstimate(window.velocities[1]);
    VertexGyroBias gyro;
    VertexAccBias acc;
    gyro.setEstimate(Eigen::Vector3d(window.truth.bwx, window.truth.bwy, window.truth.bwz));
    acc.setEstimate(Eigen::Vector3d(window.truth.bax, window.truth.bay, window.truth.baz));
    VertexGDir gravity(Eigen::Quaterniond::FromTwoVectors(
        -Eigen::Vector3d::UnitZ(), window.gravity.normalized()).toRotationMatrix());
    VertexScale scale(1.0);
    scale.setFixed(true);
    InspectableInertialEdge edge(window.integrations[0].get());
    g2o::OptimizableGraph::Vertex* vertices[] = {
        &first, &first_velocity, &gyro, &acc, &second, &second_velocity, &gravity, &scale};
    for (int i = 0; i < 8; ++i) edge.setVertex(i, vertices[i]);
    g2o::JacobianWorkspace workspace;
    workspace.updateSize(&edge);
    if (!workspace.allocate()) return Check(false, "initializer Jacobian allocation");
    edge.computeError();
    static_cast<g2o::OptimizableGraph::Edge*>(&edge)->linearizeOplus(workspace);
    bool ok = true;
    for (int vertex : {1, 2, 3, 5, 6}) {
        const Eigen::MatrixXd analytic = edge.Jacobian(vertex);
        Eigen::MatrixXd numerical(9, analytic.cols());
        // Bias correction uses IMU::Bias floats, so use a wider step for
        // bias derivatives while preserving the actual manifold updates.
        const double epsilon = vertex == 2 || vertex == 3 ? 1e-4 : 1e-6;
        for (int column = 0; column < analytic.cols(); ++column) {
            Eigen::VectorXd update = Eigen::VectorXd::Zero(analytic.cols());
            update[column] = epsilon;
            vertices[vertex]->push();
            vertices[vertex]->oplus(update.data());
            edge.computeError();
            const Eigen::Matrix<double, 9, 1> plus = edge.error();
            vertices[vertex]->pop();
            update[column] = -epsilon;
            vertices[vertex]->push();
            vertices[vertex]->oplus(update.data());
            edge.computeError();
            const Eigen::Matrix<double, 9, 1> minus = edge.error();
            vertices[vertex]->pop();
            numerical.col(column) = (plus - minus) / (2.0 * epsilon);
        }
        const double relative_error = (analytic - numerical).norm() /
            std::max(1.0, numerical.norm());
        ok &= Check(analytic.allFinite() && numerical.allFinite() && relative_error < 0.004,
                    "initializer variable Jacobian " + std::to_string(vertex) +
                    " relative error=" + std::to_string(relative_error));
    }
    return ok;
}
} // namespace

int main() {
    bool ok = true;
    SyntheticWindow moving;
    moving.Build();
    for (const Eigen::Vector3d& velocity : moving.velocities)
        ok &= Check(velocity.norm() < 5.0, "synthetic motion remains at indoor speeds");
    ok &= CheckInitializerJacobians(moving);
    std::vector<IMU::Bias> before;
    for (auto& integration : moving.integrations) before.push_back(integration->GetUpdatedBias());
    FixedScaleImuInitializer::Config config;
    config.fixed_position_sigma = 0.0001;
    config.fixed_rotation_sigma = 0.0001;
    config.acc_bias_prior_sigma = 1.5;
    FixedScaleImuInitializer::Result candidate;
    FixedScaleImuInitializer::Report report;
    std::string error;
    bool solved = SolveLocked(&moving.map, config, &candidate, &report, &error);
    std::cout << "moving solve=" << solved << " reason=" << error << " cost=" << report.final_cost
              << " rms=" << report.whitened_rms << " gravity_std=" << report.gravity_angle_std
              << " data_gravity_std=" << report.data_gravity_angle_std
              << " data_acc_std=" << report.data_acc_bias_std
              << " rank=" << report.data_rank << '\n';
    ok &= Check(solved, "informative metric window solves: " + error);
    if (solved) {
        const Eigen::Vector3d gyro(moving.truth.bwx, moving.truth.bwy, moving.truth.bwz);
        const Eigen::Vector3d acc(moving.truth.bax, moving.truth.bay, moving.truth.baz);
        std::cout << "gravity_error=" << (candidate.gravity_map - moving.gravity).norm()
                  << " gyro_error=" << (candidate.gyro_bias - gyro).norm()
                  << " acc_error=" << (candidate.acc_bias - acc).norm() << '\n';
        ok &= Check((candidate.gravity_map - moving.gravity).norm() < 0.04, "tilted gravity recovered");
        ok &= Check((candidate.gyro_bias - gyro).norm() < 0.001, "nonzero gyro bias recovered");
        ok &= Check((candidate.acc_bias - acc).norm() < 0.04, "nonzero acceleration bias recovered");
        ok &= Check(candidate.states.size() == moving.keyframes.size(), "every window velocity returned");
        for (std::size_t i = 0; i < candidate.states.size(); ++i)
        {
            ok &= Check(candidate.states[i].timestamp == moving.keyframes[i]->mTimeStamp,
                        "keyframe timestamp returned for frame " + std::to_string(i));
            ok &= Check((candidate.states[i].velocity_map - moving.velocities[i]).norm() < 0.03,
                        "metric velocity recovered for frame " + std::to_string(i));
        }
        ok &= Check(candidate.map == &moving.map && candidate.map_id == moving.map.GetId() &&
                    candidate.coordinate_revision == moving.map.GetCoordinateRevisionEpoch(), "candidate revision binding");
        ok &= Check(report.data_rank == 8 && report.uses_bias_priors, "information accounting");
        ok &= Check(report.data_gravity_angle_std < config.maximum_gravity_angle_std &&
                    std::isfinite(report.reintegrated_whitened_rms), "data-only and raw-history audits");
    }
    ok &= Check(Preserved(moving, before), "accepted candidate does not mutate live inertial state");

    const auto precise_config = config;
    config = FixedScaleImuInitializer::Config();
    solved = SolveLocked(&moving.map, config, &candidate, &report, &error);
    std::cout << "default solve=" << solved << " reason=" << error
              << " data_gravity_std=" << report.data_gravity_angle_std
              << " data_acc_std=" << report.data_acc_bias_std << '\n';
    ok &= Check(solved, "informative metric window passes default visual-uncertainty gates: " + error);
    ok &= Check(Preserved(moving, before), "default uncertainty solve preserves live state");
    config = precise_config;

    // A population-count rejection must still expose the actual map and
    // newest connected IMU chain sizes, rather than leaving report counts at
    // their zero defaults.
    FixedScaleImuInitializer::Config diagnosticsConfig;
    diagnosticsConfig.minimum_keyframes = moving.keyframes.size() + 1;
    solved = SolveLocked(&moving.map, diagnosticsConfig, &candidate, &report, &error);
    ok &= Check(!solved && error == "insufficient valid keyframes" &&
                report.map_keyframes == moving.keyframes.size() &&
                report.usable_keyframes == moving.keyframes.size() &&
                report.chain_keyframes == moving.keyframes.size() &&
                report.chain_imu_links + 1 == report.chain_keyframes &&
                report.chain_end_reason == "missing_previous_keyframe",
                "population gate reports usable count and connected chain");

    // Force rejection after optimization, proving no partial writeback.
    config.maximum_gyro_bias_norm = 1e-8;
    solved = SolveLocked(&moving.map, config, &candidate, &report, &error);
    ok &= Check(!solved && candidate.states.empty() && !report.accepted,
                "implausible bias result rejected without candidate");
    ok &= Check(Preserved(moving, before), "rejected solve preserves keyframes and original preintegrations");

    // A gap immediately before the newest keyframe cannot be bypassed by an
    // older well-supported component when initializing the current tracker.
    IMU::Preintegrated* last = moving.keyframes.back()->mpImuPreintegrated;
    moving.keyframes.back()->mpImuPreintegrated = nullptr;
    config.maximum_gyro_bias_norm = 0.3;
    solved = SolveLocked(&moving.map, config, &candidate, &report, &error);
    ok &= Check(!solved && error.find("continuous IMU") != std::string::npos &&
                report.usable_keyframes == moving.keyframes.size() &&
                report.chain_keyframes == 1 && report.chain_imu_links == 0 &&
                report.chain_end_reason == "missing_preintegration",
                "broken newest chain rejected with first break reason");
    moving.keyframes.back()->mpImuPreintegrated = last;

    IMU::Preintegrated incomplete(IMU::Bias(), moving.calibration);
    incomplete.dT = last->dT;
    incomplete.C.setIdentity();
    moving.keyframes.back()->mpImuPreintegrated = &incomplete;
    solved = SolveLocked(&moving.map, config, &candidate, &report, &error);
    ok &= Check(!solved && error.find("raw IMU interval") != std::string::npos,
                "summary without raw IMU interval cannot initialize");
    moving.keyframes.back()->mpImuPreintegrated = last;

    SyntheticWindow constant;
    constant.Build(true);
    config = FixedScaleImuInitializer::Config();
    solved = SolveLocked(&constant.map, config, &candidate, &report, &error);
    std::cout << "constant solve=" << solved << " reason=" << error << " data_rank=" << report.data_rank
              << " data_gravity_std=" << report.data_gravity_angle_std << '\n';
    ok &= Check(!solved && candidate.states.empty() && report.data_rank < 8 &&
                error.find("observability") != std::string::npos,
                "constant orientation rejected even when bias priors regularize gravity");
    config.acc_bias_prior_sigma = 1000.0;
    solved = SolveLocked(&constant.map, config, &candidate, &report, &error);
    ok &= Check(!solved && error.find("observability") != std::string::npos,
                "constant orientation cannot determine transverse gravity without meaningful bias prior");
    return ok ? 0 : 1;
}
