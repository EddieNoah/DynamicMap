#include "FixedScaleImuInitializer.h"
#include "G2oTypes.h"
#include "KeyFrame.h"
#include "Map.h"
#include "third_party/g2o/g2o/core/block_solver.h"
#include "third_party/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "third_party/g2o/g2o/solvers/linear_solver_eigen.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>

namespace ORB_SLAM3 {
namespace {
using Matrix9 = Eigen::Matrix<double, 9, 9>;
using Matrix8 = Eigen::Matrix<double, 8, 8>;

std::string LinkFailureReason(
    KeyFrame* previous, KeyFrame* current,
    const FixedScaleImuInitializer::Config& config) {
    if (!previous) return "missing_previous_keyframe";
    if (!current) return "missing_current_keyframe";
    if (current->mPrevKF != previous) return "broken_keyframe_link";
    if (!current->mpImuPreintegrated) return "missing_preintegration";
    const double dt = current->mpImuPreintegrated->dT;
    const double elapsed = current->mTimeStamp - previous->mTimeStamp;
    if (!std::isfinite(dt) || !std::isfinite(elapsed))
        return "nonfinite_imu_or_keyframe_interval";
    if (dt <= 0.0) return "nonpositive_imu_interval";
    if (dt > config.maximum_link_duration) return "imu_interval_too_long";
    if (elapsed <= 0.0) return "nonpositive_keyframe_interval";
    if (std::abs(dt - elapsed) > std::max(0.02, 0.05 * elapsed))
        return "imu_keyframe_duration_mismatch";
    return std::string();
}

std::string UnusableKeyframeReason(KeyFrame* keyframe, Map* map) {
    if (!keyframe) return "missing_previous_keyframe";
    if (keyframe->isBad()) return "previous_keyframe_bad";
    if (keyframe->GetMap() != map) return "previous_keyframe_from_other_map";
    if (!keyframe->mImuCalib.mbIsSet) return "previous_keyframe_has_no_imu_calibration";
    if (!std::isfinite(keyframe->mTimeStamp))
        return "previous_keyframe_has_nonfinite_timestamp";
    return "previous_keyframe_unusable";
}

bool MarginalizeVelocities(const Eigen::MatrixXd& hessian, Matrix8* output) {
    const Eigen::Index nv = hessian.rows() - 8;
    const Eigen::MatrixXd hvv = hessian.bottomRightCorner(nv, nv);
    Eigen::LDLT<Eigen::MatrixXd> factor(hvv);
    if (factor.info() != Eigen::Success || !factor.isPositive() ||
        factor.vectorD().minCoeff() <= 1e-12) return false;
    const Eigen::MatrixXd cross = hessian.topRightCorner(8, nv);
    *output = hessian.topLeftCorner<8, 8>() -
        cross * factor.solve(cross.transpose());
    *output = (0.5 * (*output + output->transpose())).eval();
    return output->allFinite();
}
} // namespace

bool FixedScaleImuInitializer::Solve(Map* map, const Config& config,
                                     Result* result, Report* report,
                                     std::string* error) {
    Report status;
    if (result) *result = Result();
    if (error) error->clear();
    auto reject = [&](const std::string& reason) {
        status.reason = reason;
        if (report) *report = status;
        if (error) *error = reason;
        return false;
    };
    if (!map || !result) return reject("missing map or result");
    const double positive[] = {
        config.minimum_duration, config.maximum_link_duration,
        config.gyro_bias_prior_sigma, config.acc_bias_prior_sigma,
        config.maximum_gyro_bias_norm, config.maximum_acc_bias_norm,
        config.maximum_velocity_norm, config.maximum_whitened_rms,
        config.maximum_link_whitened_rms, config.maximum_gravity_angle_std,
        config.maximum_data_gyro_bias_std, config.maximum_data_acc_bias_std,
        config.maximum_data_condition,
        config.maximum_posterior_condition};
    for (double value : positive)
        if (!std::isfinite(value) || value <= 0.0)
            return reject("invalid positive configuration value");
    if (config.minimum_keyframes < 3 ||
        config.maximum_keyframes < config.minimum_keyframes ||
        config.iterations <= 0 || !config.gyro_bias_prior.allFinite() ||
        !config.acc_bias_prior.allFinite() ||
        !std::isfinite(config.fixed_position_sigma) || config.fixed_position_sigma < 0.0 ||
        !std::isfinite(config.fixed_rotation_sigma) || config.fixed_rotation_sigma < 0.0)
        return reject("invalid initializer configuration");

    const unsigned long map_id = map->GetId();
    const std::uint64_t revision = map->GetCoordinateRevisionEpoch();
    std::vector<KeyFrame*> all = map->GetAllKeyFrames();
    status.map_keyframes = all.size();
    std::set<KeyFrame*> usable;
    for (KeyFrame* keyframe : all)
        if (keyframe && !keyframe->isBad() && keyframe->GetMap() == map &&
            keyframe->mImuCalib.mbIsSet && std::isfinite(keyframe->mTimeStamp))
            usable.insert(keyframe);
    status.usable_keyframes = usable.size();
    if (usable.empty()) {
        status.chain_end_reason = "no_usable_keyframes";
        return reject("insufficient valid keyframes");
    }
    KeyFrame* newest = *std::max_element(usable.begin(), usable.end(),
        [](KeyFrame* a, KeyFrame* b) {
            return a->mTimeStamp < b->mTimeStamp;
        });
    status.newest_keyframe_id = newest->mnId;
    std::vector<KeyFrame*> keyframes;
    std::set<KeyFrame*> visited;
    for (KeyFrame* current = newest; current && usable.count(current) &&
         keyframes.size() < config.maximum_keyframes;) {
        if (!visited.insert(current).second) {
            status.chain_end_reason = "cyclic_keyframe_chain";
            status.keyframes = keyframes.size();
            status.imu_links = keyframes.empty() ? 0 : keyframes.size() - 1;
            status.chain_keyframes = status.keyframes;
            status.chain_imu_links = status.imu_links;
            return reject("cyclic IMU keyframe chain");
        }
        keyframes.push_back(current);
        KeyFrame* previous = current->mPrevKF;
        if (!usable.count(previous)) {
            status.chain_end_reason = previous
                ? UnusableKeyframeReason(previous, map)
                : "missing_previous_keyframe";
            break;
        }
        status.chain_end_reason = LinkFailureReason(previous, current, config);
        if (!status.chain_end_reason.empty()) break;
        if (keyframes.size() == config.maximum_keyframes) {
            status.chain_end_reason = "maximum_keyframe_window_reached";
            break;
        }
        current = current->mPrevKF;
    }
    std::reverse(keyframes.begin(), keyframes.end());
    status.keyframes = keyframes.size();
    status.imu_links = keyframes.empty() ? 0 : keyframes.size() - 1;
    status.chain_keyframes = status.keyframes;
    status.chain_imu_links = status.imu_links;
    if (!keyframes.empty())
        status.duration = keyframes.back()->mTimeStamp - keyframes.front()->mTimeStamp;
    if (usable.size() < config.minimum_keyframes)
        return reject("insufficient valid keyframes");
    if (keyframes.size() < config.minimum_keyframes)
        return reject("insufficient continuous IMU links ending at newest keyframe");
    if (status.duration < config.minimum_duration)
        return reject("continuous IMU window too short");

    // Copies outlive optimizer destruction; EdgeInertialGS only ever sees
    // these private objects, including its bias-adjustment getters.
    std::vector<std::unique_ptr<IMU::Preintegrated>> integrations;
    std::vector<Matrix9, Eigen::aligned_allocator<Matrix9>> information;
    const IMU::Bias prior_bias(
        config.acc_bias_prior.x(), config.acc_bias_prior.y(), config.acc_bias_prior.z(),
        config.gyro_bias_prior.x(), config.gyro_bias_prior.y(), config.gyro_bias_prior.z());
    for (std::size_t i = 1; i < keyframes.size(); ++i) {
        std::unique_ptr<IMU::Preintegrated> copy(
            new IMU::Preintegrated(keyframes[i]->mpImuPreintegrated));
        const double expected_duration = copy->dT;
        copy->SetNewBias(prior_bias);
        // The original preintegration may have been linearized at an old
        // bias before the metric-world reset. Relinearize private copies at
        // the stated prior without touching live IMU history.
        copy->Reintegrate();
        if (!std::isfinite(copy->dT) || copy->dT <= 0.0 ||
            std::abs(copy->dT - expected_duration) > std::max(1e-5, 1e-5 * expected_duration))
            return reject("raw IMU interval is incomplete after private reintegration");
        if (!copy->C.allFinite() || !copy->dR.allFinite() ||
            !copy->dV.allFinite() || !copy->dP.allFinite() ||
            !copy->JRg.allFinite() || !copy->JVg.allFinite() ||
            !copy->JPg.allFinite() || !copy->JVa.allFinite() || !copy->JPa.allFinite())
            return reject("nonfinite preintegration");
        Matrix9 covariance = copy->C.topLeftCorner<9, 9>().cast<double>();
        covariance = (0.5 * (covariance + covariance.transpose())).eval();
        Eigen::SelfAdjointEigenSolver<Matrix9> raw_eigen(covariance);
        if (raw_eigen.info() != Eigen::Success || raw_eigen.eigenvalues().minCoeff() <= 0.0)
            return reject("nonpositive preintegration covariance");
        const double rotation_variance = config.fixed_rotation_sigma * config.fixed_rotation_sigma;
        const double position_variance = config.fixed_position_sigma * config.fixed_position_sigma;
        covariance.topLeftCorner<3, 3>().diagonal().array() += 2.0 * rotation_variance;
        covariance.block<3, 3>(3, 3).diagonal().array() +=
            rotation_variance * copy->dV.squaredNorm();
        covariance.bottomRightCorner<3, 3>().diagonal().array() +=
            2.0 * position_variance + rotation_variance * copy->dP.squaredNorm();
        Eigen::LDLT<Matrix9> factor(covariance);
        if (factor.info() != Eigen::Success || !factor.isPositive())
            return reject("invalid residual covariance");
        information.push_back(factor.solve(Matrix9::Identity()));
        integrations.push_back(std::move(copy));
    }

    g2o::SparseOptimizer optimizer;
    auto* linear = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();
    auto* block = new g2o::BlockSolverX(linear);
    optimizer.setAlgorithm(new g2o::OptimizationAlgorithmLevenberg(block));
    std::vector<VertexPose*> poses;
    std::vector<VertexVelocity*> velocities;
    int vertex_id = 0;
    for (std::size_t i = 0; i < keyframes.size(); ++i) {
        auto* pose = new VertexPose(keyframes[i]);
        pose->setId(vertex_id++);
        pose->setFixed(true);
        optimizer.addVertex(pose);
        if (!pose->estimate().Rwb.allFinite() || !pose->estimate().twb.allFinite())
            return reject("nonfinite fixed visual pose");
        poses.push_back(pose);
    }
    for (std::size_t i = 0; i < keyframes.size(); ++i) {
        const std::size_t a = i == 0 ? 0 : i - 1;
        const std::size_t b = i + 1 < keyframes.size() ? i + 1 : i;
        auto* velocity = new VertexVelocity();
        velocity->setEstimate((poses[b]->estimate().twb - poses[a]->estimate().twb) /
                              (keyframes[b]->mTimeStamp - keyframes[a]->mTimeStamp));
        velocity->setId(vertex_id++);
        optimizer.addVertex(velocity);
        velocities.push_back(velocity);
    }
    auto* gyro = new VertexGyroBias();
    gyro->setEstimate(config.gyro_bias_prior);
    gyro->setId(vertex_id++);
    optimizer.addVertex(gyro);
    auto* acc = new VertexAccBias();
    acc->setEstimate(config.acc_bias_prior);
    acc->setId(vertex_id++);
    optimizer.addVertex(acc);
    auto* gyro_prior = new EdgePriorGyro(config.gyro_bias_prior.cast<float>());
    gyro_prior->setVertex(0, gyro);
    gyro_prior->setInformation(Eigen::Matrix3d::Identity() /
                              (config.gyro_bias_prior_sigma * config.gyro_bias_prior_sigma));
    optimizer.addEdge(gyro_prior);
    auto* acc_prior = new EdgePriorAcc(config.acc_bias_prior.cast<float>());
    acc_prior->setVertex(0, acc);
    acc_prior->setInformation(Eigen::Matrix3d::Identity() /
                             (config.acc_bias_prior_sigma * config.acc_bias_prior_sigma));
    optimizer.addEdge(acc_prior);
    Eigen::Vector3d initial_gravity = velocities.back()->estimate() - velocities.front()->estimate();
    for (std::size_t i = 0; i < integrations.size(); ++i)
        initial_gravity -= poses[i]->estimate().Rwb *
            integrations[i]->GetDeltaVelocity(prior_bias).cast<double>();
    if (!initial_gravity.allFinite() || initial_gravity.norm() < 1e-3)
        return reject("undefined initial gravity direction");
    initial_gravity.normalize();
    auto* gravity = new VertexGDir(Eigen::Quaterniond::FromTwoVectors(
        -Eigen::Vector3d::UnitZ(), initial_gravity).toRotationMatrix());
    gravity->setId(vertex_id++);
    optimizer.addVertex(gravity);
    auto* scale = new VertexScale(1.0);
    scale->setId(vertex_id++);
    scale->setFixed(true);
    optimizer.addVertex(scale);
    std::vector<EdgeInertialGS*> edges;
    for (std::size_t i = 0; i < integrations.size(); ++i) {
        auto* edge = new EdgeInertialGS(integrations[i].get());
        edge->setVertex(0, poses[i]);
        edge->setVertex(1, velocities[i]);
        edge->setVertex(2, gyro);
        edge->setVertex(3, acc);
        edge->setVertex(4, poses[i + 1]);
        edge->setVertex(5, velocities[i + 1]);
        edge->setVertex(6, gravity);
        edge->setVertex(7, scale);
        edge->setInformation(information[i]);
        optimizer.addEdge(edge);
        edges.push_back(edge);
    }
    optimizer.setVerbose(false);
    if (!optimizer.initializeOptimization()) return reject("optimizer initialization failed");
    optimizer.computeActiveErrors();
    status.initial_cost = optimizer.activeChi2();
    if (!std::isfinite(status.initial_cost)) return reject("nonfinite initial cost");
    const int iterations = optimizer.optimize(config.iterations);
    optimizer.computeActiveErrors();
    status.final_cost = optimizer.activeChi2();
    if (iterations <= 0 || !std::isfinite(status.final_cost) ||
        status.final_cost > status.initial_cost + 1e-6 * (1.0 + status.initial_cost))
        return reject("inertial solve failed to reduce total cost");
    const Eigen::Vector3d g = gravity->estimate().Rwg *
        Eigen::Vector3d(0.0, 0.0, -IMU::GRAVITY_VALUE);
    if (!g.allFinite() || std::abs(g.norm() - IMU::GRAVITY_VALUE) > 1e-4 ||
        !gyro->estimate().allFinite() || !acc->estimate().allFinite() ||
        gyro->estimate().norm() > config.maximum_gyro_bias_norm ||
        acc->estimate().norm() > config.maximum_acc_bias_norm)
        return reject("nonfinite or implausible gravity/bias candidate");
    for (VertexVelocity* velocity : velocities)
        if (!velocity->estimate().allFinite() ||
            !velocity->estimate().cast<float>().allFinite() ||
            velocity->estimate().norm() > config.maximum_velocity_norm)
            return reject("nonfinite or implausible velocity candidate");

    double inertial_cost = 0.0;
    status.maximum_link_whitened_rms = 0.0;
    for (EdgeInertialGS* edge : edges) {
        const double chi2 = edge->chi2();
        if (!std::isfinite(chi2) || chi2 < 0.0) return reject("nonfinite inertial residual");
        inertial_cost += chi2;
        status.maximum_link_whitened_rms = std::max(
            status.maximum_link_whitened_rms, std::sqrt(chi2 / 9.0));
    }
    status.inertial_chi2 = inertial_cost;
    status.residual_dimensions = 9 * static_cast<int>(edges.size());
    // This count includes six stated bias prior residuals. It is diagnostic,
    // not a claim that the data-only Hessian has full rank.
    status.nominal_degrees_of_freedom = status.residual_dimensions + 6 -
        (3 * static_cast<int>(velocities.size()) + 8);
    status.whitened_rms = std::sqrt(inertial_cost / status.residual_dimensions);
    if (status.whitened_rms > config.maximum_whitened_rms ||
        status.maximum_link_whitened_rms > config.maximum_link_whitened_rms)
        return reject("inertial residual exceeds visual/IMU consistency gate");

    // Assemble data information for [bg, ba, gravity(2), all velocities].
    // Poses and scale are fixed, so no corresponding rows enter this matrix.
    const int dimension = 8 + 3 * static_cast<int>(velocities.size());
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(dimension, dimension);
    g2o::JacobianWorkspace workspace;
    for (EdgeInertialGS* edge : edges) workspace.updateSize(edge);
    if (!workspace.allocate()) return reject("Jacobian allocation failed");
    for (std::size_t i = 0; i < edges.size(); ++i) {
        static_cast<g2o::OptimizableGraph::Edge*>(edges[i])->linearizeOplus(workspace);
        const Eigen::Matrix<double, 27, 27> local = edges[i]->GetHessian2();
        const int index[14] = {0, 1, 2, 3, 4, 5, 6, 7,
            8 + 3 * static_cast<int>(i), 9 + 3 * static_cast<int>(i), 10 + 3 * static_cast<int>(i),
            11 + 3 * static_cast<int>(i), 12 + 3 * static_cast<int>(i), 13 + 3 * static_cast<int>(i)};
        for (int r = 0; r < 14; ++r)
            for (int c = 0; c < 14; ++c)
                hessian(index[r], index[c]) += local(r < 8 ? r : r + 1, c < 8 ? c : c + 1);
    }
    Matrix8 reduced;
    if (!hessian.allFinite() || !MarginalizeVelocities(hessian, &reduced))
        return reject("velocity information is singular");
    Eigen::SelfAdjointEigenSolver<Matrix8> data_eigen(reduced);
    if (data_eigen.info() != Eigen::Success) return reject("data information decomposition failed");
    status.data_minimum_eigenvalue = data_eigen.eigenvalues().minCoeff();
    const double rank_threshold = std::max(1e-8, 1e-8 * data_eigen.eigenvalues().maxCoeff());
    status.data_rank = (data_eigen.eigenvalues().array() > rank_threshold).count();
    if (status.data_rank != 8)
        return reject("weak data-only gravity/bias observability (rank < 8)");
    status.data_condition = data_eigen.eigenvalues().maxCoeff() /
        status.data_minimum_eigenvalue;
    const Matrix8 data_covariance = data_eigen.eigenvectors() *
        data_eigen.eigenvalues().cwiseInverse().asDiagonal() *
        data_eigen.eigenvectors().transpose();
    auto largest_std = [](const Eigen::MatrixXd& covariance) {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(covariance);
        if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite() ||
            eigen.eigenvalues().minCoeff() < 0.0)
            return std::numeric_limits<double>::infinity();
        return std::sqrt(eigen.eigenvalues().maxCoeff());
    };
    status.data_gyro_bias_std = largest_std(data_covariance.topLeftCorner<3, 3>());
    status.data_acc_bias_std = largest_std(data_covariance.block<3, 3>(3, 3));
    status.data_gravity_angle_std = largest_std(data_covariance.bottomRightCorner<2, 2>());
    if (!std::isfinite(status.data_condition) ||
        status.data_condition > config.maximum_data_condition ||
        status.data_gyro_bias_std > config.maximum_data_gyro_bias_std ||
        status.data_acc_bias_std > config.maximum_data_acc_bias_std ||
        status.data_gravity_angle_std > config.maximum_gravity_angle_std)
        return reject("weak data-only gravity/bias observability (uncertainty exceeds gate)");
    reduced.topLeftCorner<3, 3>().diagonal().array() +=
        1.0 / (config.gyro_bias_prior_sigma * config.gyro_bias_prior_sigma);
    reduced.block<3, 3>(3, 3).diagonal().array() +=
        1.0 / (config.acc_bias_prior_sigma * config.acc_bias_prior_sigma);
    Eigen::SelfAdjointEigenSolver<Matrix8> posterior_eigen(reduced);
    if (posterior_eigen.info() != Eigen::Success ||
        posterior_eigen.eigenvalues().minCoeff() <= 1e-10)
        return reject("posterior gravity/bias information is singular");
    status.posterior_minimum_eigenvalue = posterior_eigen.eigenvalues().minCoeff();
    status.posterior_condition = posterior_eigen.eigenvalues().maxCoeff() /
        status.posterior_minimum_eigenvalue;
    const Matrix8 covariance = posterior_eigen.eigenvectors() *
        posterior_eigen.eigenvalues().cwiseInverse().asDiagonal() *
        posterior_eigen.eigenvectors().transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> gravity_eigen(covariance.bottomRightCorner<2, 2>());
    if (gravity_eigen.info() != Eigen::Success || gravity_eigen.eigenvalues().minCoeff() < 0.0)
        return reject("invalid gravity uncertainty");
    status.gravity_angle_std = std::sqrt(gravity_eigen.eigenvalues().maxCoeff());
    if (!std::isfinite(status.posterior_condition) ||
        status.posterior_condition > config.maximum_posterior_condition ||
        !std::isfinite(status.gravity_angle_std) ||
        status.gravity_angle_std > config.maximum_gravity_angle_std)
        return reject("gravity/bias uncertainty exceeds gate (including stated bias priors)");

    const IMU::Bias bias(acc->estimate().x(), acc->estimate().y(), acc->estimate().z(),
                         gyro->estimate().x(), gyro->estimate().y(), gyro->estimate().z());
    double reintegrated_cost = 0.0;
    for (std::size_t i = 0; i < integrations.size(); ++i) {
        // EdgeInertialGS stores Jacobians by value. Keep its private source
        // unchanged and validate on a second copy repropagated at the result.
        IMU::Preintegrated exact(integrations[i].get());
        exact.SetNewBias(bias);
        exact.Reintegrate();
        const double dt = exact.dT;
        const Eigen::Matrix3d rotation = exact.GetDeltaRotation(bias).cast<double>();
        const Eigen::Matrix3d world_to_body = poses[i]->estimate().Rwb.transpose();
        Eigen::Matrix<double, 9, 1> residual;
        residual.head<3>() = LogSO3(rotation.transpose() * world_to_body *
            poses[i + 1]->estimate().Rwb);
        residual.segment<3>(3) = world_to_body *
            (velocities[i + 1]->estimate() - velocities[i]->estimate() - g * dt) -
            exact.GetDeltaVelocity(bias).cast<double>();
        residual.tail<3>() = world_to_body *
            (poses[i + 1]->estimate().twb - poses[i]->estimate().twb -
             velocities[i]->estimate() * dt - 0.5 * g * dt * dt) -
            exact.GetDeltaPosition(bias).cast<double>();
        const double chi2 = residual.dot(information[i] * residual);
        if (!residual.allFinite() || !std::isfinite(chi2) || chi2 < 0.0 ||
            std::sqrt(chi2 / 9.0) > config.maximum_link_whitened_rms)
            return reject("raw-reintegrated IMU link exceeds consistency gate");
        reintegrated_cost += chi2;
    }
    status.reintegrated_whitened_rms = std::sqrt(reintegrated_cost / status.residual_dimensions);
    if (!std::isfinite(status.reintegrated_whitened_rms) ||
        status.reintegrated_whitened_rms > config.maximum_whitened_rms)
        return reject("raw-reintegrated IMU residual exceeds consistency gate");
    if (map->GetId() != map_id || map->GetCoordinateRevisionEpoch() != revision)
        return reject("map changed while estimating inertial candidate");

    Result candidate;
    candidate.map = map;
    candidate.map_id = map_id;
    candidate.coordinate_revision = revision;
    candidate.gravity_map = g;
    candidate.gyro_bias = gyro->estimate();
    candidate.acc_bias = acc->estimate();
    for (std::size_t i = 0; i < keyframes.size(); ++i) {
        State state;
        state.keyframe = keyframes[i];
        state.keyframe_id = keyframes[i]->mnId;
        state.timestamp = keyframes[i]->mTimeStamp;
        state.velocity_map = velocities[i]->estimate();
        state.bias = bias;
        candidate.states.push_back(state);
    }
    *result = std::move(candidate);
    status.accepted = true;
    status.reason = "accepted fixed-scale inertial candidate; data-only observability verified";
    if (report) *report = status;
    return true;
}
} // namespace ORB_SLAM3
