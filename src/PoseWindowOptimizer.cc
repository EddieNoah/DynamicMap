#include "PoseWindowOptimizer.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

namespace ORB_SLAM3 {
namespace {
using Vector6d = Eigen::Matrix<double, 6, 1>;

Vector6d AbsoluteResidual(const Sophus::SE3d& estimate,
                          const Sophus::SE3d& measurement) {
    return (measurement.inverse() * estimate).log();
}
Vector6d RelativeResidual(const Sophus::SE3d& previous,
                          const Sophus::SE3d& current,
                          const Sophus::SE3d& measurement) {
    return (measurement.inverse() * current * previous.inverse()).log();
}
double RobustWeight(const Vector6d& residual, double delta) {
    const double norm = residual.norm();
    return norm <= delta || norm <= 1e-12 ? 1.0 : delta / norm;
}
}  // namespace

PoseWindowOptimizer::PoseWindowOptimizer(PoseWindowConfig config)
    : mConfig(config) {
    mConfig.window_size = std::max<std::size_t>(2, mConfig.window_size);
    mConfig.iterations = std::max(1, std::min(10, mConfig.iterations));
    mConfig.relative_weight = std::max(0.0f, mConfig.relative_weight);
    mConfig.huber_delta = std::max(0.1f, mConfig.huber_delta);
}

void PoseWindowOptimizer::Reset() { mSamples.clear(); }

bool PoseWindowOptimizer::Add(
    int frameIndex, const Sophus::SE3f& absoluteCameraFromMap,
    const Sophus::SE3f& relativeCameraMotion, bool hasRelativeMotion,
    Sophus::SE3f* optimizedCameraFromMap) {
    if (!optimizedCameraFromMap || !absoluteCameraFromMap.matrix().allFinite() ||
        (hasRelativeMotion && !relativeCameraMotion.matrix().allFinite())) {
        return false;
    }
    if (!mSamples.empty() && mSamples.back().frame_index + 1 != frameIndex) {
        Reset();
        hasRelativeMotion = false;
    }
    Sample sample;
    sample.frame_index = frameIndex;
    sample.absolute = absoluteCameraFromMap.cast<double>();
    sample.estimate = sample.absolute;
    sample.has_relative = hasRelativeMotion && !mSamples.empty();
    sample.relative_from_previous = relativeCameraMotion.cast<double>();
    if (sample.has_relative) {
        sample.estimate = sample.relative_from_previous * mSamples.back().estimate;
    }
    mSamples.push_back(sample);
    while (mSamples.size() > mConfig.window_size) mSamples.pop_front();
    const std::size_t count = mSamples.size();
    if (count < 2) {
        *optimizedCameraFromMap = absoluteCameraFromMap;
        return false;
    }
    const int dimensions = 6 * static_cast<int>(count - 1);
    const double epsilon = 1e-6;
    for (int iteration = 0; iteration < mConfig.iterations; ++iteration) {
        Eigen::MatrixXd normal = Eigen::MatrixXd::Zero(dimensions, dimensions);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimensions);
        auto Accumulate = [&](const Vector6d& residual,
                              const Eigen::MatrixXd& jacobian,
                              double baseWeight) {
            const double weight = baseWeight * RobustWeight(
                residual, static_cast<double>(mConfig.huber_delta));
            normal.noalias() += weight * jacobian.transpose() * jacobian;
            gradient.noalias() += weight * jacobian.transpose() * residual;
        };
        for (std::size_t i = 1; i < count; ++i) {
            Vector6d residual = AbsoluteResidual(
                mSamples[i].estimate, mSamples[i].absolute);
            Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(6, dimensions);
            for (int axis = 0; axis < 6; ++axis) {
                Vector6d delta = Vector6d::Zero();
                delta(axis) = epsilon;
                const Sophus::SE3d perturbed = Sophus::SE3d::exp(delta) *
                    mSamples[i].estimate;
                jacobian.col(6 * static_cast<int>(i - 1) + axis) =
                    (AbsoluteResidual(perturbed, mSamples[i].absolute) -
                     residual) / epsilon;
            }
            Accumulate(residual, jacobian, 1.0);
            if (!mSamples[i].has_relative || mConfig.relative_weight <= 0.0f) {
                continue;
            }
            residual = RelativeResidual(
                mSamples[i - 1].estimate, mSamples[i].estimate,
                mSamples[i].relative_from_previous);
            jacobian.setZero();
            for (int axis = 0; axis < 6; ++axis) {
                Vector6d delta = Vector6d::Zero();
                delta(axis) = epsilon;
                if (i > 1) {
                    const Sophus::SE3d previous = Sophus::SE3d::exp(delta) *
                        mSamples[i - 1].estimate;
                    jacobian.col(6 * static_cast<int>(i - 2) + axis) =
                        (RelativeResidual(previous, mSamples[i].estimate,
                                          mSamples[i].relative_from_previous) -
                         residual) / epsilon;
                }
                const Sophus::SE3d current = Sophus::SE3d::exp(delta) *
                    mSamples[i].estimate;
                jacobian.col(6 * static_cast<int>(i - 1) + axis) =
                    (RelativeResidual(mSamples[i - 1].estimate, current,
                                      mSamples[i].relative_from_previous) -
                     residual) / epsilon;
            }
            Accumulate(residual, jacobian, mConfig.relative_weight);
        }
        normal.diagonal().array() += 1e-8;
        const Eigen::VectorXd update = -normal.ldlt().solve(gradient);
        if (!update.allFinite()) return false;
        for (std::size_t i = 1; i < count; ++i) {
            mSamples[i].estimate = Sophus::SE3d::exp(
                update.segment<6>(6 * static_cast<int>(i - 1))) *
                mSamples[i].estimate;
        }
        if (update.norm() < 1e-7) break;
    }
    *optimizedCameraFromMap = mSamples.back().estimate.cast<float>();
    return optimizedCameraFromMap->matrix().allFinite();
}
}  // namespace ORB_SLAM3
