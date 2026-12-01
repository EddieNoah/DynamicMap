#include "GroundTruthMapBuilder.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <utility>

namespace ORB_SLAM3 {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool SetError(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

double Clamp(double value, double minimum, double maximum) {
    return std::max(minimum, std::min(maximum, value));
}

bool ValidCamera(const GroundTruthPinholeCamera& camera) {
    return std::isfinite(camera.fx) && std::isfinite(camera.fy) &&
           std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
           camera.fx > 0.0 && camera.fy > 0.0;
}

bool ValidConfig(const GroundTruthMapBuilderConfig& config) {
    return config.minimum_observations >= 2 &&
           std::isfinite(config.minimum_parallax_deg) &&
           config.minimum_parallax_deg > 0.0 &&
           config.minimum_parallax_deg < 180.0 &&
           std::isfinite(config.minimum_depth_m) &&
           config.minimum_depth_m > 0.0 &&
           std::isfinite(config.maximum_depth_m) &&
           config.maximum_depth_m > config.minimum_depth_m &&
           std::isfinite(config.maximum_camera_distance_m) &&
           config.maximum_camera_distance_m > config.minimum_depth_m &&
           std::isfinite(config.maximum_reprojection_rmse_px) &&
           config.maximum_reprojection_rmse_px > 0.0 &&
           std::isfinite(config.maximum_reprojection_error_px) &&
           config.maximum_reprojection_error_px >=
               config.maximum_reprojection_rmse_px &&
           config.maximum_optimization_iterations > 0 &&
           std::isfinite(config.huber_delta_px) &&
           config.huber_delta_px > 0.0 &&
           std::isfinite(config.convergence_tolerance_m) &&
           config.convergence_tolerance_m > 0.0 &&
           std::isfinite(config.maximum_linear_condition_number) &&
           config.maximum_linear_condition_number > 1.0 &&
           config.maximum_pair_hypotheses > 0;
}

struct PreparedObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    std::size_t source_index = 0;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    Eigen::Matrix3d world_from_camera_rotation =
        Eigen::Matrix3d::Identity();
    Eigen::Vector3d camera_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d world_ray = Eigen::Vector3d::UnitZ();
};

using PreparedObservationVector = std::vector<
    PreparedObservation, Eigen::aligned_allocator<PreparedObservation>>;

bool PrepareObservation(const GroundTruthFeatureObservation& input,
                        const GroundTruthPinholeCamera& camera,
                        std::size_t sourceIndex,
                        PreparedObservation* output) {
    if (!output || !input.pixel.allFinite() ||
        !input.world_from_camera_rotation.allFinite() ||
        !input.world_from_camera_translation.allFinite()) {
        return false;
    }
    const Eigen::Matrix3d orthogonality =
        input.world_from_camera_rotation.transpose() *
            input.world_from_camera_rotation -
        Eigen::Matrix3d::Identity();
    const double determinant = input.world_from_camera_rotation.determinant();
    if (!std::isfinite(determinant) ||
        std::abs(determinant - 1.0) > 1e-3 ||
        orthogonality.norm() > 1e-3) {
        return false;
    }

    Eigen::Vector3d cameraRay(
        (input.pixel.x() - camera.cx) / camera.fx,
        (input.pixel.y() - camera.cy) / camera.fy,
        1.0);
    if (!cameraRay.allFinite() || cameraRay.norm() <= 1e-12) return false;
    cameraRay.normalize();
    Eigen::Vector3d worldRay =
        input.world_from_camera_rotation * cameraRay;
    if (!worldRay.allFinite() || worldRay.norm() <= 1e-12) return false;
    worldRay.normalize();

    output->source_index = sourceIndex;
    output->pixel = input.pixel;
    output->world_from_camera_rotation =
        input.world_from_camera_rotation;
    output->camera_center = input.world_from_camera_translation;
    output->world_ray = worldRay;
    return true;
}

double PairParallaxDeg(const PreparedObservation& first,
                       const PreparedObservation& second) {
    const double cosine = Clamp(first.world_ray.dot(second.world_ray),
                                -1.0, 1.0);
    return std::acos(cosine) * 180.0 / kPi;
}

double MaximumParallaxDeg(const PreparedObservationVector& observations,
                          const std::vector<std::size_t>& indices) {
    double maximum = 0.0;
    for (std::size_t left = 0; left < indices.size(); ++left) {
        for (std::size_t right = left + 1; right < indices.size(); ++right) {
            maximum = std::max(
                maximum,
                PairParallaxDeg(observations[indices[left]],
                                observations[indices[right]]));
        }
    }
    return maximum;
}

bool RayLeastSquares(const PreparedObservationVector& observations,
                     const std::vector<std::size_t>& indices,
                     double maximumConditionNumber,
                     Eigen::Vector3d* position,
                     double* conditionNumber) {
    if (!position || indices.size() < 2) return false;
    Eigen::Matrix3d system = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rightHandSide = Eigen::Vector3d::Zero();
    for (std::size_t index : indices) {
        if (index >= observations.size()) return false;
        const PreparedObservation& observation = observations[index];
        const Eigen::Matrix3d projector = Eigen::Matrix3d::Identity() -
            observation.world_ray * observation.world_ray.transpose();
        system += projector;
        rightHandSide += projector * observation.camera_center;
    }

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> decomposition(system);
    if (decomposition.info() != Eigen::Success) return false;
    const Eigen::Vector3d eigenvalues = decomposition.eigenvalues();
    if (!eigenvalues.allFinite() || eigenvalues.x() <= 1e-12 ||
        eigenvalues.z() <= 0.0) {
        return false;
    }
    const double condition = eigenvalues.z() / eigenvalues.x();
    if (conditionNumber) *conditionNumber = condition;
    if (!std::isfinite(condition) || condition > maximumConditionNumber) {
        return false;
    }
    *position = decomposition.eigenvectors() *
        eigenvalues.cwiseInverse().asDiagonal() *
        decomposition.eigenvectors().transpose() * rightHandSide;
    return position->allFinite();
}

bool Project(const PreparedObservation& observation,
             const GroundTruthPinholeCamera& camera,
             const Eigen::Vector3d& position,
             Eigen::Vector2d* pixel,
             double* depth,
             double* distance) {
    if (!position.allFinite()) return false;
    const Eigen::Vector3d cameraPoint =
        observation.world_from_camera_rotation.transpose() *
        (position - observation.camera_center);
    if (!cameraPoint.allFinite() || cameraPoint.z() <= 1e-12) return false;
    if (pixel) {
        *pixel = Eigen::Vector2d(
            camera.fx * cameraPoint.x() / cameraPoint.z() + camera.cx,
            camera.fy * cameraPoint.y() / cameraPoint.z() + camera.cy);
        if (!pixel->allFinite()) return false;
    }
    if (depth) *depth = cameraPoint.z();
    if (distance) *distance = (position - observation.camera_center).norm();
    return true;
}

double HuberCost(double error, double delta) {
    if (error <= delta) return 0.5 * error * error;
    return delta * (error - 0.5 * delta);
}

double RobustCost(const PreparedObservationVector& observations,
                  const std::vector<std::size_t>& indices,
                  const GroundTruthPinholeCamera& camera,
                  const Eigen::Vector3d& position,
                  double huberDelta) {
    double cost = 0.0;
    for (std::size_t index : indices) {
        Eigen::Vector2d prediction;
        if (index >= observations.size() ||
            !Project(observations[index], camera, position, &prediction,
                     nullptr, nullptr)) {
            return std::numeric_limits<double>::infinity();
        }
        cost += HuberCost(
            (prediction - observations[index].pixel).norm(), huberDelta);
    }
    return cost;
}

bool OptimizePoint(const PreparedObservationVector& observations,
                   const std::vector<std::size_t>& indices,
                   const GroundTruthPinholeCamera& camera,
                   const GroundTruthMapBuilderConfig& config,
                   Eigen::Vector3d* position,
                   int* iterations,
                   bool* converged) {
    if (!position || indices.size() < 2 || !position->allFinite()) {
        return false;
    }
    if (iterations) *iterations = 0;
    if (converged) *converged = false;

    double currentCost = RobustCost(observations, indices, camera, *position,
                                    config.huber_delta_px);
    if (!std::isfinite(currentCost)) return false;

    for (int iteration = 0;
         iteration < config.maximum_optimization_iterations; ++iteration) {
        Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero();
        Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
        for (std::size_t index : indices) {
            if (index >= observations.size()) return false;
            const PreparedObservation& observation = observations[index];
            const Eigen::Matrix3d cameraFromWorld =
                observation.world_from_camera_rotation.transpose();
            const Eigen::Vector3d cameraPoint = cameraFromWorld *
                (*position - observation.camera_center);
            if (!cameraPoint.allFinite() || cameraPoint.z() <= 1e-12) {
                return false;
            }
            const double inverseDepth = 1.0 / cameraPoint.z();
            Eigen::Vector2d prediction(
                camera.fx * cameraPoint.x() * inverseDepth + camera.cx,
                camera.fy * cameraPoint.y() * inverseDepth + camera.cy);
            const Eigen::Vector2d residual =
                observation.pixel - prediction;
            const double residualNorm = residual.norm();
            const double robustWeight = residualNorm <= config.huber_delta_px
                ? 1.0
                : config.huber_delta_px /
                      std::max(residualNorm, 1e-12);
            const double weight = robustWeight;

            Eigen::Matrix<double, 2, 3> projectionJacobian;
            projectionJacobian <<
                camera.fx * inverseDepth, 0.0,
                -camera.fx * cameraPoint.x() * inverseDepth * inverseDepth,
                0.0, camera.fy * inverseDepth,
                -camera.fy * cameraPoint.y() * inverseDepth * inverseDepth;
            const Eigen::Matrix<double, 2, 3> jacobian =
                projectionJacobian * cameraFromWorld;
            hessian.noalias() += weight * jacobian.transpose() * jacobian;
            gradient.noalias() += weight * jacobian.transpose() * residual;
        }

        const double damping = std::max(1.0, hessian.trace()) * 1e-12;
        hessian.diagonal().array() += damping;
        const Eigen::LDLT<Eigen::Matrix3d> solver(hessian);
        if (solver.info() != Eigen::Success) return false;
        const Eigen::Vector3d step = solver.solve(gradient);
        if (solver.info() != Eigen::Success || !step.allFinite()) return false;

        bool acceptedStep = false;
        Eigen::Vector3d candidate = *position;
        double candidateCost = currentCost;
        double scale = 1.0;
        for (int lineSearch = 0; lineSearch < 12; ++lineSearch) {
            candidate = *position + scale * step;
            candidateCost = RobustCost(observations, indices, camera,
                                       candidate, config.huber_delta_px);
            if (std::isfinite(candidateCost) &&
                candidateCost <= currentCost + 1e-12) {
                acceptedStep = true;
                break;
            }
            scale *= 0.5;
        }
        if (iterations) *iterations = iteration + 1;
        if (!acceptedStep) {
            if (converged) *converged = true;
            return true;
        }

        *position = candidate;
        currentCost = candidateCost;
        if ((scale * step).norm() <= config.convergence_tolerance_m) {
            if (converged) *converged = true;
            return true;
        }
    }
    return position->allFinite();
}

struct ProjectionMetrics {
    std::vector<double> errors;
    double rmse = -1.0;
    double maximum_error = -1.0;
    double minimum_depth = -1.0;
    double maximum_depth = -1.0;
    double maximum_distance = -1.0;
    bool projection_valid = false;
};

ProjectionMetrics Measure(const PreparedObservationVector& observations,
                          const std::vector<std::size_t>& indices,
                          const GroundTruthPinholeCamera& camera,
                          const Eigen::Vector3d& position) {
    ProjectionMetrics metrics;
    metrics.errors.reserve(indices.size());
    double squaredError = 0.0;
    double minimumDepth = std::numeric_limits<double>::infinity();
    double maximumDepth = 0.0;
    double maximumDistance = 0.0;
    double maximumError = 0.0;
    for (std::size_t index : indices) {
        if (index >= observations.size()) return metrics;
        Eigen::Vector2d prediction;
        double depth = 0.0;
        double distance = 0.0;
        if (!Project(observations[index], camera, position, &prediction,
                     &depth, &distance)) {
            return metrics;
        }
        const double error =
            (prediction - observations[index].pixel).norm();
        if (!std::isfinite(error) || !std::isfinite(depth) ||
            !std::isfinite(distance)) {
            return metrics;
        }
        metrics.errors.push_back(error);
        squaredError += error * error;
        maximumError = std::max(maximumError, error);
        minimumDepth = std::min(minimumDepth, depth);
        maximumDepth = std::max(maximumDepth, depth);
        maximumDistance = std::max(maximumDistance, distance);
    }
    if (metrics.errors.empty()) return metrics;
    metrics.rmse = std::sqrt(squaredError / metrics.errors.size());
    metrics.maximum_error = maximumError;
    metrics.minimum_depth = minimumDepth;
    metrics.maximum_depth = maximumDepth;
    metrics.maximum_distance = maximumDistance;
    metrics.projection_valid = true;
    return metrics;
}

struct PairHypothesis {
    std::size_t first = 0;
    std::size_t second = 0;
    double parallax_deg = 0.0;
};

std::vector<std::size_t> CandidateInliers(
    const PreparedObservationVector& observations,
    const GroundTruthPinholeCamera& camera,
    const GroundTruthMapBuilderConfig& config,
    const Eigen::Vector3d& position,
    double* squaredError) {
    std::vector<std::size_t> inliers;
    double totalSquaredError = 0.0;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        Eigen::Vector2d prediction;
        double depth = 0.0;
        if (!Project(observations[index], camera, position, &prediction,
                     &depth, nullptr)) {
            continue;
        }
        const double error =
            (prediction - observations[index].pixel).norm();
        if (std::isfinite(error) &&
            error <= config.maximum_reprojection_error_px) {
            inliers.push_back(index);
            totalSquaredError += error * error;
        }
    }
    if (squaredError) *squaredError = totalSquaredError;
    return inliers;
}

double EstimatePositionSigmaMeters(
    const PreparedObservationVector& observations,
    const std::vector<std::size_t>& indices,
    const GroundTruthPinholeCamera& camera,
    const GroundTruthMapBuilderConfig& config,
    const Eigen::Vector3d& position) {
    if (indices.size() < 2 || !position.allFinite()) return -1.0;

    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
    for (const std::size_t index : indices) {
        if (index >= observations.size()) return -1.0;
        const PreparedObservation& observation = observations[index];
        const Eigen::Matrix3d cameraFromWorld =
            observation.world_from_camera_rotation.transpose();
        const Eigen::Vector3d cameraPoint = cameraFromWorld *
            (position - observation.camera_center);
        if (!cameraPoint.allFinite() || cameraPoint.z() <= 1e-12) {
            return -1.0;
        }

        const double inverseDepth = 1.0 / cameraPoint.z();
        const Eigen::Vector2d prediction(
            camera.fx * cameraPoint.x() * inverseDepth + camera.cx,
            camera.fy * cameraPoint.y() * inverseDepth + camera.cy);
        const double residual =
            (prediction - observation.pixel).norm();
        if (!std::isfinite(residual)) return -1.0;
        const double robustWeight = residual <= config.huber_delta_px
            ? 1.0 : config.huber_delta_px / std::max(residual, 1e-12);

        Eigen::Matrix<double, 2, 3> projectionJacobian;
        projectionJacobian <<
            camera.fx * inverseDepth, 0.0,
            -camera.fx * cameraPoint.x() * inverseDepth * inverseDepth,
            0.0, camera.fy * inverseDepth,
            -camera.fy * cameraPoint.y() * inverseDepth * inverseDepth;
        const Eigen::Matrix<double, 2, 3> jacobian =
            projectionJacobian * cameraFromWorld;
        information.noalias() +=
            robustWeight * jacobian.transpose() * jacobian;
    }

    information = 0.5 * (information + information.transpose()).eval();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> decomposition(
        information);
    if (decomposition.info() != Eigen::Success ||
        !decomposition.eigenvalues().allFinite() ||
        decomposition.eigenvalues().minCoeff() <= 1e-12) {
        return -1.0;
    }

    // Pixel noise is assumed to have a one-pixel standard deviation. The
    // inverse normal matrix is therefore a metric point covariance.
    const double meanVariance =
        decomposition.eigenvalues().cwiseInverse().sum() / 3.0;
    const double sigma = std::sqrt(std::max(0.0, meanVariance));
    return std::isfinite(sigma) && sigma > 0.0 ? sigma : -1.0;
}

void CountRejection(GroundTruthLandmarkRejection rejection,
                    GroundTruthMapBuildReport* report) {
    if (!report) return;
    switch (rejection) {
        case GroundTruthLandmarkRejection::NONE:
            break;
        case GroundTruthLandmarkRejection::INVALID_INPUT:
            ++report->rejected_invalid_input;
            break;
        case GroundTruthLandmarkRejection::INSUFFICIENT_OBSERVATIONS:
            ++report->rejected_insufficient_observations;
            break;
        case GroundTruthLandmarkRejection::INSUFFICIENT_PARALLAX:
            ++report->rejected_insufficient_parallax;
            break;
        case GroundTruthLandmarkRejection::ILL_CONDITIONED_GEOMETRY:
            ++report->rejected_ill_conditioned_geometry;
            break;
        case GroundTruthLandmarkRejection::INSUFFICIENT_INLIERS:
            ++report->rejected_insufficient_inliers;
            break;
        case GroundTruthLandmarkRejection::OPTIMIZATION_FAILED:
            ++report->rejected_optimization_failed;
            break;
        case GroundTruthLandmarkRejection::DEPTH_OUT_OF_RANGE:
            ++report->rejected_depth_out_of_range;
            break;
        case GroundTruthLandmarkRejection::DISTANCE_OUT_OF_RANGE:
            ++report->rejected_distance_out_of_range;
            break;
        case GroundTruthLandmarkRejection::REPROJECTION_ERROR:
            ++report->rejected_reprojection_error;
            break;
    }
}

void Reject(GroundTruthLandmarkRejection rejection,
            GroundTruthLandmarkResult* result) {
    result->diagnostics.accepted = false;
    result->diagnostics.rejection = rejection;
}

}  // namespace

const char* GroundTruthLandmarkRejectionName(
    GroundTruthLandmarkRejection rejection) {
    switch (rejection) {
        case GroundTruthLandmarkRejection::NONE:
            return "none";
        case GroundTruthLandmarkRejection::INVALID_INPUT:
            return "invalid_input";
        case GroundTruthLandmarkRejection::INSUFFICIENT_OBSERVATIONS:
            return "insufficient_observations";
        case GroundTruthLandmarkRejection::INSUFFICIENT_PARALLAX:
            return "insufficient_parallax";
        case GroundTruthLandmarkRejection::ILL_CONDITIONED_GEOMETRY:
            return "ill_conditioned_geometry";
        case GroundTruthLandmarkRejection::INSUFFICIENT_INLIERS:
            return "insufficient_inliers";
        case GroundTruthLandmarkRejection::OPTIMIZATION_FAILED:
            return "optimization_failed";
        case GroundTruthLandmarkRejection::DEPTH_OUT_OF_RANGE:
            return "depth_out_of_range";
        case GroundTruthLandmarkRejection::DISTANCE_OUT_OF_RANGE:
            return "distance_out_of_range";
        case GroundTruthLandmarkRejection::REPROJECTION_ERROR:
            return "reprojection_error";
    }
    return "unknown";
}

GroundTruthMapBuilder::GroundTruthMapBuilder(
    GroundTruthMapBuilderConfig config)
    : mConfig(std::move(config)) {}

bool GroundTruthMapBuilder::ReconstructLandmark(
    const GroundTruthPinholeCamera& camera,
    const GroundTruthLandmarkInput& input,
    GroundTruthLandmarkResult* result,
    std::string* error) const {
    if (!result) return SetError(error, "landmark result is null");
    *result = GroundTruthLandmarkResult();
    result->map_point_id = input.map_point_id;
    result->diagnostics.input_observations = input.observations.size();
    if (!ValidCamera(camera)) {
        Reject(GroundTruthLandmarkRejection::INVALID_INPUT, result);
        return SetError(error, "pinhole camera intrinsics are invalid");
    }
    if (!ValidConfig(mConfig)) {
        Reject(GroundTruthLandmarkRejection::INVALID_INPUT, result);
        return SetError(error, "ground-truth map builder configuration is invalid");
    }

    PreparedObservationVector observations;
    observations.reserve(input.observations.size());
    for (std::size_t index = 0; index < input.observations.size(); ++index) {
        PreparedObservation observation;
        if (PrepareObservation(input.observations[index], camera, index,
                               &observation)) {
            observations.push_back(std::move(observation));
        } else {
            ++result->diagnostics.invalid_observations;
        }
    }
    result->diagnostics.valid_observations = observations.size();
    if (observations.size() < mConfig.minimum_observations) {
        Reject(GroundTruthLandmarkRejection::INSUFFICIENT_OBSERVATIONS, result);
        if (error) error->clear();
        return true;
    }

    std::vector<std::size_t> allIndices(observations.size());
    std::iota(allIndices.begin(), allIndices.end(), 0);
    result->diagnostics.maximum_parallax_deg =
        MaximumParallaxDeg(observations, allIndices);
    if (result->diagnostics.maximum_parallax_deg <
        mConfig.minimum_parallax_deg) {
        Reject(GroundTruthLandmarkRejection::INSUFFICIENT_PARALLAX, result);
        if (error) error->clear();
        return true;
    }

    std::vector<PairHypothesis> pairs;
    pairs.reserve(observations.size() * (observations.size() - 1) / 2);
    for (std::size_t first = 0; first < observations.size(); ++first) {
        for (std::size_t second = first + 1; second < observations.size();
             ++second) {
            const double parallax =
                PairParallaxDeg(observations[first], observations[second]);
            if (parallax <= 1e-6) continue;
            pairs.push_back(PairHypothesis{first, second, parallax});
        }
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const PairHypothesis& left, const PairHypothesis& right) {
                  if (left.parallax_deg != right.parallax_deg) {
                      return left.parallax_deg > right.parallax_deg;
                  }
                  if (left.first != right.first) {
                      return left.first < right.first;
                  }
                  return left.second < right.second;
              });
    if (pairs.size() > mConfig.maximum_pair_hypotheses) {
        // Taking only the widest pairs can make one bad observation dominate
        // every retained hypothesis. Select in deterministic matching rounds:
        // each observation participates at most once per round, while pairs
        // within a round still retain the widest-baseline ordering.
        std::vector<PairHypothesis> selected;
        selected.reserve(mConfig.maximum_pair_hypotheses);
        std::vector<unsigned char> pairSelected(pairs.size(), 0);
        while (selected.size() < mConfig.maximum_pair_hypotheses) {
            std::vector<unsigned char> observationUsed(
                observations.size(), 0);
            bool added = false;
            for (std::size_t index = 0;
                 index < pairs.size() &&
                 selected.size() < mConfig.maximum_pair_hypotheses;
                 ++index) {
                if (pairSelected[index] != 0) continue;
                const PairHypothesis& pair = pairs[index];
                if (observationUsed[pair.first] != 0 ||
                    observationUsed[pair.second] != 0) {
                    continue;
                }
                selected.push_back(pair);
                pairSelected[index] = 1;
                observationUsed[pair.first] = 1;
                observationUsed[pair.second] = 1;
                added = true;
            }
            if (!added) break;
        }
        pairs = std::move(selected);
    }

    std::vector<std::size_t> bestInliers;
    Eigen::Vector3d bestPosition = Eigen::Vector3d::Zero();
    double bestSquaredError = std::numeric_limits<double>::infinity();
    double bestCondition = -1.0;
    bool triangulatedHypothesis = false;

    auto considerHypothesis = [&](const std::vector<std::size_t>& indices) {
        Eigen::Vector3d candidate;
        double condition = -1.0;
        if (!RayLeastSquares(observations, indices,
                             mConfig.maximum_linear_condition_number,
                             &candidate, &condition)) {
            return;
        }
        triangulatedHypothesis = true;
        double squaredError = 0.0;
        std::vector<std::size_t> inliers = CandidateInliers(
            observations, camera, mConfig, candidate, &squaredError);
        if (inliers.size() > bestInliers.size() ||
            (inliers.size() == bestInliers.size() &&
             squaredError < bestSquaredError)) {
            bestInliers = std::move(inliers);
            bestPosition = candidate;
            bestSquaredError = squaredError;
            bestCondition = condition;
        }
    };

    // The all-view estimate is inexpensive and often already optimal. Pair
    // hypotheses recover when a small number of associations are wrong.
    considerHypothesis(allIndices);
    for (const PairHypothesis& pair : pairs) {
        considerHypothesis({pair.first, pair.second});
        ++result->diagnostics.pair_hypotheses_tested;
    }
    if (bestInliers.size() < mConfig.minimum_observations) {
        Reject(triangulatedHypothesis
                   ? GroundTruthLandmarkRejection::INSUFFICIENT_INLIERS
                   : GroundTruthLandmarkRejection::ILL_CONDITIONED_GEOMETRY,
               result);
        result->diagnostics.inlier_observations = bestInliers.size();
        result->diagnostics.outlier_observations =
            observations.size() - bestInliers.size();
        if (error) error->clear();
        return true;
    }

    int totalIterations = 0;
    bool optimizationConverged = false;
    double finalCondition = bestCondition;
    double initialRmse = -1.0;
    Eigen::Vector3d position = bestPosition;

    // Refit after every pruning pass so rejected observations cannot pull the
    // accepted point. Usually the first pass is sufficient.
    for (std::size_t pass = 0; pass <= observations.size(); ++pass) {
        if (MaximumParallaxDeg(observations, bestInliers) <
            mConfig.minimum_parallax_deg) {
            Reject(GroundTruthLandmarkRejection::INSUFFICIENT_PARALLAX, result);
            if (error) error->clear();
            return true;
        }
        if (!RayLeastSquares(observations, bestInliers,
                             mConfig.maximum_linear_condition_number,
                             &position, &finalCondition)) {
            Reject(GroundTruthLandmarkRejection::ILL_CONDITIONED_GEOMETRY,
                   result);
            if (error) error->clear();
            return true;
        }
        const ProjectionMetrics initial =
            Measure(observations, bestInliers, camera, position);
        if (!initial.projection_valid) {
            Reject(GroundTruthLandmarkRejection::OPTIMIZATION_FAILED, result);
            if (error) error->clear();
            return true;
        }
        if (pass == 0) initialRmse = initial.rmse;

        int iterations = 0;
        bool converged = false;
        if (!OptimizePoint(observations, bestInliers, camera, mConfig,
                           &position, &iterations, &converged)) {
            Reject(GroundTruthLandmarkRejection::OPTIMIZATION_FAILED, result);
            if (error) error->clear();
            return true;
        }
        totalIterations += iterations;
        optimizationConverged = optimizationConverged || converged;

        const ProjectionMetrics optimized =
            Measure(observations, bestInliers, camera, position);
        if (!optimized.projection_valid) {
            Reject(GroundTruthLandmarkRejection::OPTIMIZATION_FAILED, result);
            if (error) error->clear();
            return true;
        }
        std::vector<std::size_t> retained;
        retained.reserve(bestInliers.size());
        for (std::size_t offset = 0; offset < bestInliers.size(); ++offset) {
            if (optimized.errors[offset] <=
                mConfig.maximum_reprojection_error_px) {
                retained.push_back(bestInliers[offset]);
            }
        }
        if (retained.size() < mConfig.minimum_observations) {
            Reject(GroundTruthLandmarkRejection::INSUFFICIENT_INLIERS, result);
            result->diagnostics.inlier_observations = retained.size();
            result->diagnostics.outlier_observations =
                observations.size() - retained.size();
            if (error) error->clear();
            return true;
        }
        if (retained.size() == bestInliers.size()) break;
        bestInliers = std::move(retained);
    }

    const ProjectionMetrics finalMetrics =
        Measure(observations, bestInliers, camera, position);
    if (!finalMetrics.projection_valid) {
        Reject(GroundTruthLandmarkRejection::OPTIMIZATION_FAILED, result);
        if (error) error->clear();
        return true;
    }

    GroundTruthLandmarkDiagnostics& diagnostics = result->diagnostics;
    diagnostics.inlier_observations = bestInliers.size();
    diagnostics.outlier_observations = observations.size() - bestInliers.size();
    diagnostics.optimization_iterations = totalIterations;
    diagnostics.optimization_converged = optimizationConverged;
    diagnostics.maximum_parallax_deg =
        MaximumParallaxDeg(observations, bestInliers);
    diagnostics.linear_condition_number = finalCondition;
    diagnostics.initial_reprojection_rmse_px = initialRmse;
    diagnostics.final_reprojection_rmse_px = finalMetrics.rmse;
    diagnostics.maximum_reprojection_error_px = finalMetrics.maximum_error;
    diagnostics.minimum_depth_m = finalMetrics.minimum_depth;
    diagnostics.maximum_depth_m = finalMetrics.maximum_depth;
    diagnostics.maximum_camera_distance_m = finalMetrics.maximum_distance;
    diagnostics.triangulation_position_sigma_m =
        EstimatePositionSigmaMeters(observations, bestInliers, camera,
                                    mConfig, position);

    if (finalMetrics.minimum_depth < mConfig.minimum_depth_m ||
        finalMetrics.maximum_depth > mConfig.maximum_depth_m) {
        Reject(GroundTruthLandmarkRejection::DEPTH_OUT_OF_RANGE, result);
    } else if (finalMetrics.maximum_distance >
               mConfig.maximum_camera_distance_m) {
        Reject(GroundTruthLandmarkRejection::DISTANCE_OUT_OF_RANGE, result);
    } else if (finalMetrics.rmse > mConfig.maximum_reprojection_rmse_px ||
               finalMetrics.maximum_error >
                   mConfig.maximum_reprojection_error_px) {
        Reject(GroundTruthLandmarkRejection::REPROJECTION_ERROR, result);
    } else {
        diagnostics.accepted = true;
        diagnostics.rejection = GroundTruthLandmarkRejection::NONE;
        result->position = position;
        result->inlier_observation_indices.reserve(bestInliers.size());
        for (std::size_t index : bestInliers) {
            result->inlier_observation_indices.push_back(
                observations[index].source_index);
        }
    }
    if (error) error->clear();
    return true;
}

bool GroundTruthMapBuilder::Build(
    const GroundTruthPinholeCamera& camera,
    const GroundTruthLandmarkInputVector& inputs,
    GroundTruthMapBuildResult* result,
    std::string* error) const {
    if (!result) return SetError(error, "map build result is null");
    *result = GroundTruthMapBuildResult();
    if (!ValidCamera(camera)) {
        return SetError(error, "pinhole camera intrinsics are invalid");
    }
    if (!ValidConfig(mConfig)) {
        return SetError(error, "ground-truth map builder configuration is invalid");
    }

    result->report.input_landmarks = inputs.size();
    result->landmark_results.reserve(inputs.size());
    result->positions.reserve(inputs.size());
    result->map_point_ids.reserve(inputs.size());
    result->accepted_input_indices.reserve(inputs.size());
    std::vector<double> acceptedRmse;
    acceptedRmse.reserve(inputs.size());
    std::vector<double> acceptedPositionSigma;
    acceptedPositionSigma.reserve(inputs.size());

    for (std::size_t index = 0; index < inputs.size(); ++index) {
        GroundTruthLandmarkResult landmark;
        std::string landmarkError;
        if (!ReconstructLandmark(camera, inputs[index], &landmark,
                                 &landmarkError)) {
            return SetError(error, landmarkError);
        }
        result->report.input_observations +=
            landmark.diagnostics.input_observations;
        result->report.valid_observations +=
            landmark.diagnostics.valid_observations;
        result->report.invalid_observations +=
            landmark.diagnostics.invalid_observations;
        result->report.inlier_observations +=
            landmark.diagnostics.inlier_observations;
        result->report.outlier_observations +=
            landmark.diagnostics.outlier_observations;
        if (landmark.diagnostics.accepted) {
            ++result->report.accepted_landmarks;
            result->positions.push_back(landmark.position);
            result->map_point_ids.push_back(landmark.map_point_id);
            result->accepted_input_indices.push_back(index);
            acceptedRmse.push_back(
                landmark.diagnostics.final_reprojection_rmse_px);
            if (landmark.diagnostics.triangulation_position_sigma_m >= 0.0) {
                acceptedPositionSigma.push_back(
                    landmark.diagnostics.triangulation_position_sigma_m);
            }
        } else {
            ++result->report.rejected_landmarks;
            CountRejection(landmark.diagnostics.rejection, &result->report);
        }
        result->landmark_results.push_back(std::move(landmark));
    }

    if (!acceptedRmse.empty()) {
        result->report.mean_reprojection_rmse_px =
            std::accumulate(acceptedRmse.begin(), acceptedRmse.end(), 0.0) /
            static_cast<double>(acceptedRmse.size());
        std::sort(acceptedRmse.begin(), acceptedRmse.end());
        const std::size_t p95Index = std::min(
            acceptedRmse.size() - 1,
            static_cast<std::size_t>(
                std::ceil(0.95 * acceptedRmse.size())) - 1);
        result->report.p95_reprojection_rmse_px = acceptedRmse[p95Index];
        result->report.maximum_reprojection_rmse_px = acceptedRmse.back();
    }
    if (!acceptedPositionSigma.empty()) {
        result->report.mean_triangulation_position_sigma_m =
            std::accumulate(acceptedPositionSigma.begin(),
                            acceptedPositionSigma.end(), 0.0) /
            static_cast<double>(acceptedPositionSigma.size());
        std::sort(acceptedPositionSigma.begin(), acceptedPositionSigma.end());
        const std::size_t p95Index = std::min(
            acceptedPositionSigma.size() - 1,
            static_cast<std::size_t>(
                std::ceil(0.95 * acceptedPositionSigma.size())) - 1);
        result->report.p95_triangulation_position_sigma_m =
            acceptedPositionSigma[p95Index];
        result->report.maximum_triangulation_position_sigma_m =
            acceptedPositionSigma.back();
    }
    if (error) error->clear();
    return true;
}

bool GroundTruthMapBuilder::RefineFeatureObservations(
    const GroundTruthPinholeCamera& camera,
    const VisualFeatureObservationVector& observations,
    VisualFeatureObservationVector* refined,
    FixedPoseFeatureRefinementReport* report,
    std::string* error) const {
    if (!refined) return SetError(error, "refined observations output is null");
    refined->clear();
    FixedPoseFeatureRefinementReport localReport;
    localReport.input_observations = observations.size();

    using TrackKey = std::tuple<uint32_t, uint64_t, uint64_t, uint64_t>;
    std::map<TrackKey, std::vector<std::size_t>> tracks;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const VisualFeatureObservation& observation = observations[index];
        if (observation.track_id == kInvalidVisualTrackId ||
            observation.geometry_source !=
                VisualObservationGeometrySource::TRIANGULATED_MAP_POINT) {
            continue;
        }
        tracks[TrackKey(observation.source_id,
                        observation.bridge_generation,
                        observation.segment_id,
                        observation.track_id)].push_back(index);
    }
    localReport.input_tracks = tracks.size();

    std::vector<unsigned char> retained(observations.size(), 0);
    std::vector<Eigen::Vector3d,
                Eigen::aligned_allocator<Eigen::Vector3d>> positions(
        observations.size(), Eigen::Vector3d::Zero());
    std::vector<float> positionSigmas(observations.size(), -1.f);
    std::vector<uint32_t> triangulationSupports(observations.size(), 0);
    for (const auto& item : tracks) {
        GroundTruthLandmarkInput input;
        input.map_point_id = std::get<3>(item.first);
        std::vector<std::size_t> sourceIndices;
        sourceIndices.reserve(item.second.size());
        std::set<int> observedFrames;
        for (const std::size_t index : item.second) {
            const VisualFeatureObservation& observation = observations[index];
            if (!observation.has_projection_geometry ||
                !observation.has_camera_center ||
                observation.frame_index < 0 ||
                !observation.pixel.allFinite() ||
                !observation.map_from_camera_rotation.allFinite() ||
                !observation.camera_center.allFinite()) {
                continue;
            }
            // Replayed/merged observations from one image are one geometric
            // constraint. Counting duplicates would artificially reduce the
            // triangulation covariance and inflate independent support.
            if (!observedFrames.insert(observation.frame_index).second) continue;
            GroundTruthFeatureObservation fixed;
            fixed.pixel = observation.pixel.cast<double>();
            fixed.world_from_camera_rotation =
                observation.map_from_camera_rotation.cast<double>();
            fixed.world_from_camera_translation =
                observation.camera_center.cast<double>();
            fixed.keyframe_id = static_cast<uint64_t>(observation.frame_index);
            fixed.timestamp = observation.timestamp;
            input.observations.push_back(std::move(fixed));
            sourceIndices.push_back(index);
        }

        GroundTruthLandmarkResult result;
        std::string landmarkError;
        if (!ReconstructLandmark(camera, input, &result, &landmarkError)) {
            return SetError(error, landmarkError);
        }
        if (!result.diagnostics.accepted) {
            ++localReport.rejected_tracks;
            localReport.rejected_observations += item.second.size();
            continue;
        }
        ++localReport.refined_tracks;
        for (const std::size_t inlier : result.inlier_observation_indices) {
            if (inlier >= sourceIndices.size()) continue;
            const std::size_t source = sourceIndices[inlier];
            retained[source] = 1;
            positions[source] = result.position;
            positionSigmas[source] = result.diagnostics.triangulation_position_sigma_m;
            triangulationSupports[source] = result.inlier_observation_indices.size();
        }
        localReport.rejected_observations +=
            item.second.size() - result.inlier_observation_indices.size();
    }

    refined->reserve(observations.size());
    for (std::size_t index = 0; index < observations.size(); ++index) {
        if (retained[index] == 0) continue;
        VisualFeatureObservation output = observations[index];
        output.position = positions[index].cast<float>();
        output.triangulation_observations = triangulationSupports[index];
        output.local_position_uncertainty_m = positionSigmas[index];
        if (positionSigmas[index] >= 0.f) {
            const float translation = std::max(0.f, output.bridge_translation_uncertainty_m);
            const float rotation = std::max(0.f, output.bridge_rotation_uncertainty_m);
            output.position_uncertainty_m = std::sqrt(positionSigmas[index] * positionSigmas[index] +
                                                     translation * translation + rotation * rotation);
        }
        output.descriptor = observations[index].descriptor.clone();
        refined->push_back(std::move(output));
    }
    localReport.output_observations = refined->size();
    if (report) *report = localReport;
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
