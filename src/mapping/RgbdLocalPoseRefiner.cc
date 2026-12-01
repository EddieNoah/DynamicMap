#include "RgbdLocalPoseRefiner.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace ORB_SLAM3 {
namespace {

constexpr float kPi = 3.14159265358979323846f;

Eigen::Vector3f Apply(const Eigen::Matrix4f& transform,
                      const Eigen::Vector3f& point) {
    const Eigen::Vector4f result = transform * Eigen::Vector4f(
        point.x(), point.y(), point.z(), 1.0f);
    const float w = std::abs(result.w()) > 1e-9f ? result.w() : 1.0f;
    return result.head<3>() / w;
}

float Quantile(std::vector<float> values, float quantile) {
    values.erase(std::remove_if(values.begin(), values.end(),
        [](float value) { return !std::isfinite(value); }), values.end());
    if (values.empty()) return std::numeric_limits<float>::infinity();
    quantile = std::max(0.0f, std::min(1.0f, quantile));
    const size_t index = static_cast<size_t>(std::lround(
        quantile * static_cast<float>(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

Eigen::Matrix3f ProjectRotation(const Eigen::Matrix3f& value) {
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(
        value, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3f rotation = svd.matrixU() * svd.matrixV().transpose();
    if (rotation.determinant() < 0.0f) {
        Eigen::Matrix3f u = svd.matrixU();
        u.col(2) *= -1.0f;
        rotation = u * svd.matrixV().transpose();
    }
    return rotation;
}

Eigen::Vector3f RotationVector(const Eigen::Matrix3f& value) {
    const Eigen::AngleAxisf angleAxis(ProjectRotation(value));
    if (!std::isfinite(angleAxis.angle()) ||
        !angleAxis.axis().allFinite() ||
        std::abs(angleAxis.angle()) < 1e-8f) {
        return Eigen::Vector3f::Zero();
    }
    return angleAxis.axis() * angleAxis.angle();
}

Eigen::Matrix3f RotationFromVector(const Eigen::Vector3f& value) {
    const float angle = value.norm();
    if (!std::isfinite(angle) || angle < 1e-8f) {
        return Eigen::Matrix3f::Identity();
    }
    return Eigen::AngleAxisf(angle, value / angle).toRotationMatrix();
}

float RotationDegrees(const Eigen::Matrix4f& transform) {
    return RotationVector(transform.block<3, 3>(0, 0)).norm() *
           180.0f / kPi;
}

Eigen::Matrix4f CapCorrection(const Eigen::Matrix4f& value,
                              const Eigen::Vector3f& pivot,
                              float maximumDisplacement,
                              float maximumRotation) {
    Eigen::Vector3f rotationVector = RotationVector(
        value.block<3, 3>(0, 0));
    const float angle = rotationVector.norm();
    if (angle > maximumRotation && angle > 1e-8f) {
        rotationVector *= maximumRotation / angle;
    }
    const Eigen::Matrix3f rotation = RotationFromVector(rotationVector);

    Eigen::Vector3f displacement = Apply(value, pivot) - pivot;
    const float displacementNorm = displacement.norm();
    if (displacementNorm > maximumDisplacement &&
        displacementNorm > 1e-8f) {
        displacement *= maximumDisplacement / displacementNorm;
    }

    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    result.block<3, 3>(0, 0) = rotation;
    result.block<3, 1>(0, 3) = pivot + displacement - rotation * pivot;
    return result;
}

LocalPosePointVector TransformPoints(
    const LocalPosePointVector& points,
    const Eigen::Matrix4f& transform) {
    LocalPosePointVector result;
    result.reserve(points.size());
    for (const Eigen::Vector3f& point : points) {
        result.push_back(Apply(transform, point));
    }
    return result;
}

struct CorrespondenceSet {
    std::vector<int> source_indices;
    std::vector<int> target_indices;
    std::vector<float> distances;
};

CorrespondenceSet FindUniqueCorrespondences(
    const LocalPosePointVector& source,
    const pcl::KdTreeFLANN<pcl::PointXYZ>& tree,
    float maximumDistance) {
    struct BestMatch {
        int source = -1;
        float distance = std::numeric_limits<float>::infinity();
    };
    std::unordered_map<int, BestMatch> bestByTarget;
    bestByTarget.reserve(source.size());
    const float maximumSquared = maximumDistance * maximumDistance;
    std::vector<int> indices(1);
    std::vector<float> squared(1);
    for (size_t index = 0; index < source.size(); ++index) {
        const Eigen::Vector3f& point = source[index];
        if (!point.allFinite()) continue;
        const pcl::PointXYZ query(point.x(), point.y(), point.z());
        if (tree.nearestKSearch(query, 1, indices, squared) <= 0 ||
            squared[0] > maximumSquared) {
            continue;
        }
        const float distance = std::sqrt(std::max(0.0f, squared[0]));
        auto& best = bestByTarget[indices[0]];
        if (distance < best.distance) {
            best.source = static_cast<int>(index);
            best.distance = distance;
        }
    }

    CorrespondenceSet result;
    result.source_indices.reserve(bestByTarget.size());
    result.target_indices.reserve(bestByTarget.size());
    result.distances.reserve(bestByTarget.size());
    for (const auto& entry : bestByTarget) {
        if (entry.second.source < 0) continue;
        result.source_indices.push_back(entry.second.source);
        result.target_indices.push_back(entry.first);
        result.distances.push_back(entry.second.distance);
    }
    return result;
}

float RobustMedian(const LocalPosePointVector& source,
                   const pcl::KdTreeFLANN<pcl::PointXYZ>& tree,
                   float maximumDistance) {
    const CorrespondenceSet correspondences = FindUniqueCorrespondences(
        source, tree, maximumDistance);
    return Quantile(correspondences.distances, 0.50f);
}

LocalPosePointVector DownsampleDeterministic(
    const LocalPosePointVector& points,
    float voxelSize,
    int maximumPoints) {
    struct Accumulator {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        int count = 0;
    };
    std::map<std::tuple<int, int, int>, Accumulator> voxels;
    const float size = std::max(0.01f, voxelSize);
    for (const Eigen::Vector3f& point : points) {
        if (!point.allFinite()) continue;
        const auto key = std::make_tuple(
            static_cast<int>(std::floor(point.x() / size)),
            static_cast<int>(std::floor(point.y() / size)),
            static_cast<int>(std::floor(point.z() / size)));
        auto& accumulator = voxels[key];
        accumulator.sum += point.cast<double>();
        ++accumulator.count;
    }

    LocalPosePointVector output;
    output.reserve(voxels.size());
    for (const auto& entry : voxels) {
        if (entry.second.count <= 0) continue;
        output.push_back((entry.second.sum /
            static_cast<double>(entry.second.count)).cast<float>());
    }
    if (maximumPoints <= 0 ||
        output.size() <= static_cast<size_t>(maximumPoints)) {
        return output;
    }

    LocalPosePointVector limited;
    limited.reserve(static_cast<size_t>(maximumPoints));
    const double stride = static_cast<double>(output.size()) /
                          static_cast<double>(maximumPoints);
    for (int index = 0; index < maximumPoints; ++index) {
        const size_t selected = std::min(
            output.size() - 1,
            static_cast<size_t>(std::floor(index * stride)));
        limited.push_back(output[selected]);
    }
    return limited;
}

struct BootstrapBlock {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    int begin = 0;
    int end = 0;
    int center = 0;
    Eigen::Vector3f pivot = Eigen::Vector3f::Zero();
    LocalPosePointVector points;
};

using BootstrapBlockVector = std::vector<
    BootstrapBlock, Eigen::aligned_allocator<BootstrapBlock>>;

struct BootstrapPass {
    LocalPoseMatrixVector corrections;
    std::vector<uint8_t> constrained;
    std::vector<RgbdLocalPoseWindowReport> accepted_reports;
    int accepted = 0;
};

struct BootstrapEdgeConsensus {
    bool accepted = false;
    float displacement_disagreement_m =
        std::numeric_limits<float>::infinity();
    float rotation_disagreement_deg =
        std::numeric_limits<float>::infinity();
};

float CorrectionTransitionDisplacement(
    const Eigen::Matrix4f& first,
    const Eigen::Matrix4f& second,
    const Eigen::Vector3f& pivot) {
    return (Apply(first, pivot) - Apply(second, pivot)).norm();
}

float CorrectionTransitionRotation(
    const Eigen::Matrix4f& first,
    const Eigen::Matrix4f& second) {
    const Eigen::Matrix3f relative =
        first.block<3, 3>(0, 0) *
        second.block<3, 3>(0, 0).transpose();
    return RotationVector(relative).norm() * 180.0f / kPi;
}

BootstrapPass RunBootstrapPass(
    const BootstrapBlockVector& blocks,
    const RgbdLocalPoseRefinementConfig& config,
    bool forward) {
    BootstrapPass pass;
    pass.corrections.assign(
        blocks.size(), Eigen::Matrix4f::Identity());
    pass.constrained.assign(blocks.size(), 0);
    if (blocks.empty()) return pass;

    const int count = static_cast<int>(blocks.size());
    const int direction = forward ? 1 : -1;
    const int anchor = forward ? 0 : count - 1;
    pass.constrained[static_cast<size_t>(anchor)] = 1;

    RgbdLocalPoseRefinementConfig localConfig = config;
    localConfig.maximum_correspondence_m = std::min(
        config.maximum_correspondence_m,
        std::max(0.05f, config.bootstrap_max_correspondence_m));
    const int history = std::max(1, config.bootstrap_history_blocks);
    const int maximumPoints = std::max(
        config.minimum_matches,
        config.bootstrap_max_points_per_block * history);

    for (int ordinal = 1; ordinal < count; ++ordinal) {
        const int blockIndex = anchor + direction * ordinal;
        const int previousIndex = blockIndex - direction;
        LocalPosePointVector target;
        for (int offset = 1; offset <= history; ++offset) {
            const int targetIndex = blockIndex - direction * offset;
            if (targetIndex < 0 || targetIndex >= count) break;
            const auto transformed = TransformPoints(
                blocks[static_cast<size_t>(targetIndex)].points,
                pass.corrections[static_cast<size_t>(targetIndex)]);
            target.insert(target.end(), transformed.begin(), transformed.end());
        }
        target = DownsampleDeterministic(
            target, config.bootstrap_voxel_m, maximumPoints);
        if (target.size() < static_cast<size_t>(
                std::max(3, config.minimum_matches)) ||
            blocks[static_cast<size_t>(blockIndex)].points.size() <
                static_cast<size_t>(std::max(3, config.minimum_matches))) {
            pass.corrections[static_cast<size_t>(blockIndex)] =
                pass.corrections[static_cast<size_t>(previousIndex)];
            continue;
        }

        RgbdLocalPoseRefiner refiner(target, localConfig);
        RgbdLocalPoseWindow candidate = refiner.RefineWindow(
            blocks[static_cast<size_t>(blockIndex)].points,
            blocks[static_cast<size_t>(blockIndex)].center,
            blocks[static_cast<size_t>(blockIndex)].begin,
            blocks[static_cast<size_t>(blockIndex)].end,
            pass.corrections[static_cast<size_t>(previousIndex)]);
        const Eigen::Matrix4f& previous =
            pass.corrections[static_cast<size_t>(previousIndex)];
        const float transitionDisplacement =
            CorrectionTransitionDisplacement(
                candidate.correction, previous,
                blocks[static_cast<size_t>(blockIndex)].pivot);
        const float transitionRotation = CorrectionTransitionRotation(
            candidate.correction, previous);
        const bool transitionAccepted =
            transitionDisplacement <=
                std::max(0.01f, config.bootstrap_max_transition_m) &&
            transitionRotation <=
                std::max(0.1f, config.bootstrap_max_transition_deg);
        if (candidate.report.accepted && transitionAccepted) {
            pass.corrections[static_cast<size_t>(blockIndex)] =
                candidate.correction;
            pass.constrained[static_cast<size_t>(blockIndex)] = 1;
            pass.accepted_reports.push_back(candidate.report);
            ++pass.accepted;
        } else {
            pass.corrections[static_cast<size_t>(blockIndex)] = previous;
        }
    }
    return pass;
}

std::vector<BootstrapEdgeConsensus> BuildBootstrapEdgeConsensus(
    const BootstrapBlockVector& blocks,
    const BootstrapPass& forward,
    const BootstrapPass& backward,
    const RgbdLocalPoseRefinementConfig& config) {
    std::vector<BootstrapEdgeConsensus> result(blocks.size());
    for (size_t index = 1; index < blocks.size(); ++index) {
        // The forward pass accepts edge (i-1, i) while processing i. The
        // backward pass observes the same edge while processing i-1.
        if (!forward.constrained[index] ||
            !backward.constrained[index - 1]) {
            continue;
        }

        const Eigen::Vector3f pivot = 0.5f * (
            blocks[index - 1].pivot + blocks[index].pivot);
        const Eigen::Vector3f forwardIncrement =
            Apply(forward.corrections[index], pivot) -
            Apply(forward.corrections[index - 1], pivot);
        const Eigen::Vector3f backwardIncrement =
            Apply(backward.corrections[index], pivot) -
            Apply(backward.corrections[index - 1], pivot);

        const Eigen::Matrix3f forwardRotation =
            forward.corrections[index].block<3, 3>(0, 0) *
            forward.corrections[index - 1]
                .block<3, 3>(0, 0).transpose();
        const Eigen::Matrix3f backwardRotation =
            backward.corrections[index].block<3, 3>(0, 0) *
            backward.corrections[index - 1]
                .block<3, 3>(0, 0).transpose();

        BootstrapEdgeConsensus& consensus = result[index];
        consensus.displacement_disagreement_m =
            (forwardIncrement - backwardIncrement).norm();
        consensus.rotation_disagreement_deg = RotationVector(
            forwardRotation * backwardRotation.transpose()).norm() *
            180.0f / kPi;
        consensus.accepted =
            std::isfinite(consensus.displacement_disagreement_m) &&
            std::isfinite(consensus.rotation_disagreement_deg) &&
            consensus.displacement_disagreement_m <= std::max(
                0.005f, config.bootstrap_max_edge_disagreement_m) &&
            consensus.rotation_disagreement_deg <= std::max(
                0.05f, config.bootstrap_max_edge_disagreement_deg);
    }
    return result;
}

Eigen::Matrix4f AverageCorrectionsAtPivot(
    const Eigen::Vector3f& pivot,
    const Eigen::Matrix4f& first,
    float firstWeight,
    const Eigen::Matrix4f& second,
    float secondWeight,
    float identityWeight,
    const RgbdLocalPoseRefinementConfig& config) {
    Eigen::Vector3f displacement = Eigen::Vector3f::Zero();
    Eigen::Vector3f rotation = Eigen::Vector3f::Zero();
    float total = std::max(0.0f, identityWeight);
    if (firstWeight > 0.0f && first.allFinite()) {
        displacement += firstWeight * (Apply(first, pivot) - pivot);
        rotation += firstWeight * RotationVector(
            first.block<3, 3>(0, 0));
        total += firstWeight;
    }
    if (secondWeight > 0.0f && second.allFinite()) {
        displacement += secondWeight * (Apply(second, pivot) - pivot);
        rotation += secondWeight * RotationVector(
            second.block<3, 3>(0, 0));
        total += secondWeight;
    }
    if (total <= 1e-6f) return Eigen::Matrix4f::Identity();
    displacement /= total;
    rotation /= total;
    const Eigen::Matrix3f rotationMatrix = RotationFromVector(rotation);
    Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
    correction.block<3, 3>(0, 0) = rotationMatrix;
    correction.block<3, 1>(0, 3) =
        pivot + displacement - rotationMatrix * pivot;
    return CapCorrection(
        correction, pivot,
        std::max(0.01f, config.maximum_correction_m),
        std::max(0.1f, config.maximum_rotation_deg) * kPi / 180.0f);
}

Eigen::Matrix4f ScaleCorrectionAtPivot(
    const Eigen::Matrix4f& correction,
    const Eigen::Vector3f& pivot,
    float scale) {
    scale = std::max(0.0f, std::min(1.0f, scale));
    const Eigen::Vector3f rotationVector = scale * RotationVector(
        correction.block<3, 3>(0, 0));
    const Eigen::Matrix3f rotation = RotationFromVector(rotationVector);
    const Eigen::Vector3f displacement = scale * (
        Apply(correction, pivot) - pivot);
    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    result.block<3, 3>(0, 0) = rotation;
    result.block<3, 1>(0, 3) =
        pivot + displacement - rotation * pivot;
    return result;
}

} // namespace

RgbdLocalPoseRefiner::RgbdLocalPoseRefiner(
    const LocalPosePointVector& target,
    const RgbdLocalPoseRefinementConfig& config)
    : mConfig(config),
      mTarget(new pcl::PointCloud<pcl::PointXYZ>()) {
    mTarget->reserve(target.size());
    for (const Eigen::Vector3f& point : target) {
        if (point.allFinite()) {
            mTarget->push_back(pcl::PointXYZ(point.x(), point.y(), point.z()));
        }
    }
    if (!mTarget->empty()) mTree.setInputCloud(mTarget);
    mTargetNormals.assign(
        mTarget->size(), Eigen::Vector3f::Zero());
    mTargetNormalState.assign(mTarget->size(), 0);
}

bool RgbdLocalPoseRefiner::IsReady() const {
    return mTarget && mTarget->size() >= static_cast<size_t>(
        std::max(3, mConfig.minimum_matches));
}

size_t RgbdLocalPoseRefiner::TargetSize() const {
    return mTarget ? mTarget->size() : 0;
}

bool RgbdLocalPoseRefiner::TargetNormal(
    int targetIndex, Eigen::Vector3f& normal) const {
    if (!mTarget || targetIndex < 0 ||
        targetIndex >= static_cast<int>(mTarget->size())) {
        return false;
    }
    const size_t index = static_cast<size_t>(targetIndex);
    if (mTargetNormalState[index] != 0) {
        if (mTargetNormalState[index] == 2) {
            normal = mTargetNormals[index];
            return true;
        }
        return false;
    }

    const int neighbors = std::max(6, mConfig.normal_neighbors);
    std::vector<int> indices(static_cast<size_t>(neighbors));
    std::vector<float> squared(static_cast<size_t>(neighbors));
    const pcl::PointXYZ& query = (*mTarget)[index];
    const int found = mTree.nearestKSearch(
        query, neighbors, indices, squared);
    if (found < 6) {
        mTargetNormalState[index] = 1;
        return false;
    }

    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (int ordinal = 0; ordinal < found; ++ordinal) {
        const pcl::PointXYZ& point = (*mTarget)[
            static_cast<size_t>(indices[static_cast<size_t>(ordinal)])];
        center += Eigen::Vector3d(point.x, point.y, point.z);
    }
    center /= static_cast<double>(found);
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (int ordinal = 0; ordinal < found; ++ordinal) {
        const pcl::PointXYZ& point = (*mTarget)[
            static_cast<size_t>(indices[static_cast<size_t>(ordinal)])];
        const Eigen::Vector3d offset =
            Eigen::Vector3d(point.x, point.y, point.z) - center;
        covariance += offset * offset.transpose();
    }
    covariance /= static_cast<double>(found);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    if (solver.info() != Eigen::Success) {
        mTargetNormalState[index] = 1;
        return false;
    }
    const Eigen::Vector3d eigenvalues =
        solver.eigenvalues().cwiseMax(0.0);
    const double sum = eigenvalues.sum();
    const double curvature = sum > 1e-12
        ? eigenvalues.x() / sum
        : std::numeric_limits<double>::infinity();
    const Eigen::Vector3d candidate = solver.eigenvectors().col(0);
    if (!std::isfinite(curvature) ||
        curvature > static_cast<double>(
            std::max(0.001f, mConfig.maximum_normal_curvature)) ||
        !candidate.allFinite() || candidate.norm() < 0.9) {
        mTargetNormalState[index] = 1;
        return false;
    }
    mTargetNormals[index] = candidate.cast<float>().normalized();
    mTargetNormalState[index] = 2;
    normal = mTargetNormals[index];
    return true;
}

bool RgbdLocalPoseRefiner::EstimatePointToPlaneIncrement(
    const LocalPosePointVector& source,
    const std::vector<int>& targetIndices,
    const std::vector<float>& distances,
    const Eigen::Vector3f& pivot,
    Eigen::Matrix4f& increment) const {
    if (!mConfig.use_point_to_plane || !mTarget ||
        source.size() != targetIndices.size() ||
        source.size() != distances.size() || source.size() < 6) {
        return false;
    }

    Eigen::Matrix<double, 6, 6> hessian =
        Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> gradient =
        Eigen::Matrix<double, 6, 1>::Zero();
    const double huber = static_cast<double>(
        std::max(0.005f, mConfig.huber_m));
    int normalsUsed = 0;
    for (size_t index = 0; index < source.size(); ++index) {
        Eigen::Vector3f normal;
        if (!TargetNormal(targetIndices[index], normal)) continue;
        const pcl::PointXYZ& targetPoint = (*mTarget)[
            static_cast<size_t>(targetIndices[index])];
        const Eigen::Vector3f target(
            targetPoint.x, targetPoint.y, targetPoint.z);
        const Eigen::Vector3f lever = source[index] - pivot;
        const double residual = static_cast<double>(
            normal.dot(source[index] - target));
        if (!std::isfinite(residual)) continue;
        const double absoluteResidual = std::abs(residual);
        const double robustWeight = absoluteResidual > huber
            ? huber / std::max(1e-9, absoluteResidual)
            : 1.0;
        const double distanceWeight = 1.0 /
            std::max(0.02, static_cast<double>(distances[index]));
        const double weight = robustWeight * std::min(10.0, distanceWeight);
        Eigen::Matrix<double, 6, 1> jacobian;
        jacobian.head<3>() = lever.cross(normal).cast<double>();
        jacobian.tail<3>() = normal.cast<double>();
        hessian.noalias() += weight * jacobian * jacobian.transpose();
        gradient.noalias() += weight * jacobian * residual;
        ++normalsUsed;
    }
    const int minimumNormals = std::max(
        6, static_cast<int>(std::ceil(
            mConfig.minimum_normal_match_ratio *
            static_cast<float>(source.size()))));
    if (normalsUsed < minimumNormals) return false;

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> spectrum(
        hessian);
    if (spectrum.info() != Eigen::Success) return false;
    const double maximumEigenvalue = spectrum.eigenvalues().maxCoeff();
    if (!std::isfinite(maximumEigenvalue) || maximumEigenvalue <= 1e-9) {
        return false;
    }
    int constrainedDimensions = 0;
    const double minimumEigenRatio = std::max(
        1e-8, static_cast<double>(mConfig.point_to_plane_min_eigen_ratio));
    for (int index = 0; index < 6; ++index) {
        if (spectrum.eigenvalues()[index] >
            maximumEigenvalue * minimumEigenRatio) {
            ++constrainedDimensions;
        }
    }
    if (constrainedDimensions < std::max(
            1, std::min(6, mConfig.minimum_point_to_plane_rank))) {
        return false;
    }

    const double damping = std::max(
        1e-8, static_cast<double>(mConfig.point_to_plane_damping)) *
        std::max(1.0, hessian.trace() / 6.0);
    // Solve only in observable eigendirections. Long warehouse aisles often
    // leave translation along the aisle weakly constrained; forcing an LDLT
    // solution in that direction creates exactly the shearing seen in dense
    // shelves. The null space remains at the incoming ORB-SLAM estimate.
    Eigen::Matrix<double, 6, 1> step =
        Eigen::Matrix<double, 6, 1>::Zero();
    for (int index = 0; index < 6; ++index) {
        const double eigenvalue = spectrum.eigenvalues()[index];
        if (eigenvalue <= maximumEigenvalue * minimumEigenRatio) continue;
        const Eigen::Matrix<double, 6, 1> direction =
            spectrum.eigenvectors().col(index);
        step.noalias() -= direction *
            (direction.dot(gradient) / (eigenvalue + damping));
    }
    if (!step.allFinite()) return false;

    const Eigen::Vector3f rotationVector =
        step.head<3>().cast<float>();
    const Eigen::Vector3f displacement =
        step.tail<3>().cast<float>();
    const Eigen::Matrix3f rotation = RotationFromVector(rotationVector);
    increment = Eigen::Matrix4f::Identity();
    increment.block<3, 3>(0, 0) = rotation;
    increment.block<3, 1>(0, 3) =
        pivot + displacement - rotation * pivot;
    return increment.allFinite();
}

Eigen::Matrix4f RgbdLocalPoseRefiner::EstimateWeightedRigid(
    const LocalPosePointVector& source,
    const LocalPosePointVector& target,
    const std::vector<float>& weights) {
    if (source.size() != target.size() || source.size() != weights.size() ||
        source.size() < 3) {
        return Eigen::Matrix4f::Identity();
    }
    double weightSum = 0.0;
    Eigen::Vector3d sourceCenter = Eigen::Vector3d::Zero();
    Eigen::Vector3d targetCenter = Eigen::Vector3d::Zero();
    for (size_t index = 0; index < source.size(); ++index) {
        const double weight = std::max(0.0, static_cast<double>(weights[index]));
        if (!source[index].allFinite() || !target[index].allFinite() ||
            !std::isfinite(weight) || weight <= 0.0) {
            continue;
        }
        weightSum += weight;
        sourceCenter += weight * source[index].cast<double>();
        targetCenter += weight * target[index].cast<double>();
    }
    if (weightSum <= 1e-9) return Eigen::Matrix4f::Identity();
    sourceCenter /= weightSum;
    targetCenter /= weightSum;

    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (size_t index = 0; index < source.size(); ++index) {
        const double weight = std::max(0.0, static_cast<double>(weights[index]));
        if (!source[index].allFinite() || !target[index].allFinite() ||
            !std::isfinite(weight) || weight <= 0.0) {
            continue;
        }
        covariance += weight *
            (source[index].cast<double>() - sourceCenter) *
            (target[index].cast<double>() - targetCenter).transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d rotation = svd.matrixV() * svd.matrixU().transpose();
    if (rotation.determinant() < 0.0) {
        Eigen::Matrix3d v = svd.matrixV();
        v.col(2) *= -1.0;
        rotation = v * svd.matrixU().transpose();
    }
    const Eigen::Vector3d translation =
        targetCenter - rotation * sourceCenter;
    if (!rotation.allFinite() || !translation.allFinite()) {
        return Eigen::Matrix4f::Identity();
    }
    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    result.block<3, 3>(0, 0) = rotation.cast<float>();
    result.block<3, 1>(0, 3) = translation.cast<float>();
    return result;
}

RgbdLocalPoseWindow RgbdLocalPoseRefiner::RefineWindow(
    const LocalPosePointVector& source,
    int center,
    int begin,
    int end,
    const Eigen::Matrix4f& initial) const {
    RgbdLocalPoseWindow result;
    result.center = center;
    result.begin = begin;
    result.end = end;
    result.correction = initial;
    result.report.source_points = static_cast<int>(source.size());
    if (!source.empty()) {
        for (const Eigen::Vector3f& point : source) result.pivot += point;
        result.pivot /= static_cast<float>(source.size());
    }
    if (!IsReady() || source.size() < static_cast<size_t>(
            std::max(3, mConfig.minimum_matches))) {
        return result;
    }

    const float maximumDistance = std::max(
        0.02f, mConfig.maximum_correspondence_m);
    const float huber = std::max(0.005f, mConfig.huber_m);
    const float maxStepDisplacement = std::min(
        0.15f, std::max(0.01f, mConfig.maximum_correction_m / 3.0f));
    const float maxStepRotation = std::min(
        1.0f, std::max(0.1f, mConfig.maximum_rotation_deg / 2.0f)) *
        kPi / 180.0f;
    const float maxRotation = std::max(0.1f, mConfig.maximum_rotation_deg) *
        kPi / 180.0f;

    Eigen::Matrix4f current = initial;
    LocalPosePointVector transformed = TransformPoints(source, current);
    result.report.median_before_m = RobustMedian(
        transformed, mTree, maximumDistance);

    for (int iteration = 0;
         iteration < std::max(1, mConfig.maximum_iterations); ++iteration) {
        transformed = TransformPoints(source, current);
        const CorrespondenceSet correspondences = FindUniqueCorrespondences(
            transformed, mTree, maximumDistance);
        if (correspondences.source_indices.size() < static_cast<size_t>(
                std::max(3, mConfig.minimum_matches))) {
            break;
        }
        const float cutoff = Quantile(
            correspondences.distances, mConfig.trim_quantile);

        LocalPosePointVector matchedSource;
        LocalPosePointVector matchedTarget;
        std::vector<float> weights;
        std::vector<int> matchedTargetIndices;
        std::vector<float> matchedDistances;
        matchedSource.reserve(correspondences.distances.size());
        matchedTarget.reserve(correspondences.distances.size());
        weights.reserve(correspondences.distances.size());
        matchedTargetIndices.reserve(correspondences.distances.size());
        matchedDistances.reserve(correspondences.distances.size());
        for (size_t index = 0; index < correspondences.distances.size(); ++index) {
            const float residual = correspondences.distances[index];
            if (!std::isfinite(residual) || residual > cutoff) continue;
            const int sourceIndex = correspondences.source_indices[index];
            const int targetIndex = correspondences.target_indices[index];
            const pcl::PointXYZ& targetPoint = (*mTarget)[targetIndex];
            matchedSource.push_back(transformed[sourceIndex]);
            matchedTarget.push_back(Eigen::Vector3f(
                targetPoint.x, targetPoint.y, targetPoint.z));
            weights.push_back(residual > huber
                ? huber / std::max(1e-6f, residual) : 1.0f);
            matchedTargetIndices.push_back(targetIndex);
            matchedDistances.push_back(residual);
        }
        if (matchedSource.size() < 3) break;

        const Eigen::Vector3f transformedPivot = Apply(current, result.pivot);
        Eigen::Matrix4f increment = Eigen::Matrix4f::Identity();
        if (!EstimatePointToPlaneIncrement(
                matchedSource, matchedTargetIndices, matchedDistances,
                transformedPivot, increment)) {
            increment = EstimateWeightedRigid(
                matchedSource, matchedTarget, weights);
        }
        increment = CapCorrection(
            increment, transformedPivot, maxStepDisplacement, maxStepRotation);
        current = increment * current;
        current = CapCorrection(
            current, result.pivot,
            std::max(0.01f, mConfig.maximum_correction_m), maxRotation);

        const float stepDisplacement =
            (Apply(increment, transformedPivot) - transformedPivot).norm();
        if (stepDisplacement < 0.002f &&
            RotationDegrees(increment) < 0.02f) {
            break;
        }
    }

    transformed = TransformPoints(source, current);
    const CorrespondenceSet finalCorrespondences = FindUniqueCorrespondences(
        transformed, mTree, maximumDistance);
    result.report.matches = static_cast<int>(
        finalCorrespondences.source_indices.size());
    result.report.inlier_ratio = static_cast<float>(result.report.matches) /
        static_cast<float>(std::max<size_t>(1, source.size()));
    result.report.median_after_m = Quantile(
        finalCorrespondences.distances, 0.50f);
    result.report.correction_displacement_m =
        (Apply(current, result.pivot) - result.pivot).norm();
    result.report.correction_rotation_deg = RotationDegrees(current);

    const bool finiteResidual =
        std::isfinite(result.report.median_after_m);
    const bool nonDegrading = finiteResidual &&
        (!std::isfinite(result.report.median_before_m) ||
         result.report.median_after_m <=
             result.report.median_before_m + 0.002f);
    const bool improved = finiteResidual &&
        (!std::isfinite(result.report.median_before_m) ||
         result.report.median_after_m <=
             0.99f * result.report.median_before_m ||
         result.report.median_after_m <=
             result.report.median_before_m -
                 std::max(0.0f, mConfig.minimum_improvement_m));
    const bool stableNearIdentity = finiteResidual &&
        result.report.median_after_m <= mConfig.accepted_residual_m &&
        result.report.correction_displacement_m <= 0.02f &&
        result.report.correction_rotation_deg <= 0.15f;
    result.report.accepted =
        result.report.matches >= std::max(3, mConfig.minimum_matches) &&
        result.report.inlier_ratio >= mConfig.minimum_inlier_ratio &&
        result.report.correction_displacement_m <=
            mConfig.maximum_correction_m + 1e-4f &&
        result.report.correction_rotation_deg <=
            mConfig.maximum_rotation_deg + 1e-4f &&
        nonDegrading &&
        (improved || stableNearIdentity);
    result.correction = result.report.accepted
        ? current : initial;
    return result;
}

LocalPoseMatrixVector RgbdLocalPoseRefiner::BlendCorrections(
    const LocalPosePointVector& framePivots,
    const RgbdLocalPoseWindowVector& windows,
    std::vector<int>* supportWindows) const {
    LocalPoseMatrixVector result(
        framePivots.size(), Eigen::Matrix4f::Identity());
    if (supportWindows) supportWindows->assign(framePivots.size(), 0);
    if (framePivots.empty()) return result;
    const float sigma = static_cast<float>(std::max(1, mConfig.window_step));
    const float maximumRotation =
        std::max(0.1f, mConfig.maximum_rotation_deg) * kPi / 180.0f;

    const auto independentBlend = [&]() {
        for (size_t frameIndex = 0; frameIndex < framePivots.size(); ++frameIndex) {
            Eigen::Vector3f displacementSum = Eigen::Vector3f::Zero();
            Eigen::Vector3f rotationSum = Eigen::Vector3f::Zero();
            float weightSum = std::max(0.0f, mConfig.temporal_regularization);
            int support = 0;
            for (const RgbdLocalPoseWindow& window : windows) {
                if (!window.report.accepted) continue;
                const float distance =
                    (static_cast<float>(frameIndex) -
                     static_cast<float>(window.center)) / sigma;
                const float weight = std::exp(-0.5f * distance * distance);
                if (weight < 0.02f) continue;
                displacementSum += weight * (
                    Apply(window.correction, framePivots[frameIndex]) -
                    framePivots[frameIndex]);
                rotationSum += weight * RotationVector(
                    window.correction.block<3, 3>(0, 0));
                weightSum += weight;
                ++support;
            }
            if (support == 0 || weightSum <= 1e-6f) continue;
            const Eigen::Vector3f displacement = displacementSum / weightSum;
            const Eigen::Vector3f rotationVector = rotationSum / weightSum;
            const Eigen::Matrix3f rotation = RotationFromVector(rotationVector);
            Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
            correction.block<3, 3>(0, 0) = rotation;
            correction.block<3, 1>(0, 3) =
                framePivots[frameIndex] + displacement -
                rotation * framePivots[frameIndex];
            result[frameIndex] = CapCorrection(
                correction, framePivots[frameIndex],
                std::max(0.01f, mConfig.maximum_correction_m),
                maximumRotation);
            if (supportWindows) (*supportWindows)[frameIndex] = support;
        }
    };

    if (!mConfig.trajectory_smoothing_enabled) {
        independentBlend();
        return result;
    }

    const int frameCount = static_cast<int>(framePivots.size());
    std::vector<double> diagonal(
        static_cast<size_t>(frameCount),
        std::max(1e-6, static_cast<double>(
            std::max(0.0f, mConfig.temporal_regularization))));
    std::vector<double> firstOffDiagonal(
        static_cast<size_t>(std::max(0, frameCount - 1)), 0.0);
    std::vector<double> secondOffDiagonal(
        static_cast<size_t>(std::max(0, frameCount - 2)), 0.0);
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(frameCount, 6);
    std::vector<int> directSupport(static_cast<size_t>(frameCount), 0);
    int anchors = 0;

    for (const RgbdLocalPoseWindow& window : windows) {
        if (!window.report.accepted || !window.correction.allFinite()) continue;
        const float before = window.report.median_before_m;
        const float after = window.report.median_after_m;
        const float gain = std::isfinite(before) && std::isfinite(after)
            ? std::max(0.0f, before - after)
            : std::max(0.002f, mConfig.minimum_improvement_m);
        const float gainScale = std::max(
            0.002f, mConfig.minimum_improvement_m);
        const float gainConfidence = std::max(
            0.15f, std::min(2.0f, gain / gainScale));
        const float inlierConfidence = std::max(
            0.25f, std::min(1.5f,
                window.report.inlier_ratio /
                std::max(0.01f, mConfig.minimum_inlier_ratio)));
        const float matchConfidence = std::max(
            0.25f, std::min(1.0f,
                static_cast<float>(window.report.matches) /
                static_cast<float>(std::max(1, mConfig.minimum_matches))));
        const float confidence = std::sqrt(
            gainConfidence * inlierConfidence * matchConfidence);

        int begin = std::max(0, window.begin);
        int end = std::min(frameCount, window.end);
        if (begin >= end) {
            begin = std::max(0, std::min(frameCount - 1, window.center));
            end = begin + 1;
        }
        const Eigen::Vector3f rotationVector = RotationVector(
            window.correction.block<3, 3>(0, 0));
        for (int frame = begin; frame < end; ++frame) {
            if (!framePivots[static_cast<size_t>(frame)].allFinite()) continue;
            const float normalizedDistance =
                (static_cast<float>(frame) -
                 static_cast<float>(window.center)) / sigma;
            const double weight = static_cast<double>(confidence) *
                std::exp(-0.5 * normalizedDistance * normalizedDistance);
            if (!std::isfinite(weight) || weight < 1e-4) continue;
            const Eigen::Vector3f displacement =
                Apply(window.correction,
                      framePivots[static_cast<size_t>(frame)]) -
                framePivots[static_cast<size_t>(frame)];
            if (!displacement.allFinite() || !rotationVector.allFinite()) continue;
            diagonal[static_cast<size_t>(frame)] += weight;
            for (int axis = 0; axis < 3; ++axis) {
                rhs(frame, axis) += weight * displacement[axis];
                rhs(frame, axis + 3) += weight * rotationVector[axis];
            }
            ++directSupport[static_cast<size_t>(frame)];
            ++anchors;
        }
    }

    if (anchors == 0) return result;

    const double velocityWeight = std::max(
        0.0, static_cast<double>(
            mConfig.trajectory_velocity_regularization));
    for (int frame = 0; frame + 1 < frameCount; ++frame) {
        diagonal[static_cast<size_t>(frame)] += velocityWeight;
        diagonal[static_cast<size_t>(frame + 1)] += velocityWeight;
        firstOffDiagonal[static_cast<size_t>(frame)] -= velocityWeight;
    }
    const double accelerationWeight = std::max(
        0.0, static_cast<double>(
            mConfig.trajectory_acceleration_regularization));
    for (int frame = 0; frame + 2 < frameCount; ++frame) {
        diagonal[static_cast<size_t>(frame)] += accelerationWeight;
        diagonal[static_cast<size_t>(frame + 1)] += 4.0 * accelerationWeight;
        diagonal[static_cast<size_t>(frame + 2)] += accelerationWeight;
        firstOffDiagonal[static_cast<size_t>(frame)] -=
            2.0 * accelerationWeight;
        firstOffDiagonal[static_cast<size_t>(frame + 1)] -=
            2.0 * accelerationWeight;
        secondOffDiagonal[static_cast<size_t>(frame)] += accelerationWeight;
    }

    std::vector<Eigen::Triplet<double>> coefficients;
    coefficients.reserve(static_cast<size_t>(5 * frameCount));
    for (int frame = 0; frame < frameCount; ++frame) {
        coefficients.emplace_back(
            frame, frame, diagonal[static_cast<size_t>(frame)]);
        if (frame + 1 < frameCount) {
            const double value = firstOffDiagonal[static_cast<size_t>(frame)];
            coefficients.emplace_back(frame, frame + 1, value);
            coefficients.emplace_back(frame + 1, frame, value);
        }
        if (frame + 2 < frameCount) {
            const double value = secondOffDiagonal[static_cast<size_t>(frame)];
            coefficients.emplace_back(frame, frame + 2, value);
            coefficients.emplace_back(frame + 2, frame, value);
        }
    }
    Eigen::SparseMatrix<double> normalMatrix(frameCount, frameCount);
    normalMatrix.setFromTriplets(coefficients.begin(), coefficients.end());
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(normalMatrix);
    if (solver.info() != Eigen::Success) {
        independentBlend();
        return result;
    }
    const Eigen::MatrixXd solution = solver.solve(rhs);
    if (solver.info() != Eigen::Success || !solution.allFinite()) {
        result.assign(framePivots.size(), Eigen::Matrix4f::Identity());
        if (supportWindows) supportWindows->assign(framePivots.size(), 0);
        independentBlend();
        return result;
    }

    std::vector<int> effectiveSupport = directSupport;
    const int maximumGap = std::max(
        0, mConfig.trajectory_max_interpolation_gap_frames);
    int previousSupported = -1;
    int firstSupported = -1;
    int lastSupported = -1;
    for (int frame = 0; frame < frameCount; ++frame) {
        if (directSupport[static_cast<size_t>(frame)] <= 0) continue;
        if (firstSupported < 0) firstSupported = frame;
        lastSupported = frame;
        if (previousSupported >= 0 &&
            frame - previousSupported - 1 <= maximumGap) {
            for (int fill = previousSupported + 1; fill < frame; ++fill) {
                effectiveSupport[static_cast<size_t>(fill)] = 1;
            }
        }
        previousSupported = frame;
    }
    // Keep a bounded transition zone around the first/last data anchor. The
    // identity term in the normal equations makes these tails decay smoothly;
    // dropping them outright would reintroduce a one-keyframe pose jump.
    if (firstSupported >= 0 && maximumGap > 0) {
        for (int frame = std::max(0, firstSupported - maximumGap);
             frame < firstSupported; ++frame) {
            effectiveSupport[static_cast<size_t>(frame)] = 1;
        }
        for (int frame = lastSupported + 1;
             frame < std::min(frameCount, lastSupported + maximumGap + 1);
             ++frame) {
            effectiveSupport[static_cast<size_t>(frame)] = 1;
        }
    }

    for (int frame = 0; frame < frameCount; ++frame) {
        if (effectiveSupport[static_cast<size_t>(frame)] <= 0) continue;
        const Eigen::Vector3f displacement =
            solution.block<1, 3>(frame, 0).transpose().cast<float>();
        const Eigen::Vector3f rotationVector =
            solution.block<1, 3>(frame, 3).transpose().cast<float>();
        const Eigen::Matrix3f rotation = RotationFromVector(rotationVector);
        Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
        correction.block<3, 3>(0, 0) = rotation;
        correction.block<3, 1>(0, 3) =
            framePivots[static_cast<size_t>(frame)] + displacement -
            rotation * framePivots[static_cast<size_t>(frame)];
        result[static_cast<size_t>(frame)] = CapCorrection(
            correction, framePivots[static_cast<size_t>(frame)],
            std::max(0.01f, mConfig.maximum_correction_m), maximumRotation);
        if (supportWindows) {
            (*supportWindows)[static_cast<size_t>(frame)] =
                effectiveSupport[static_cast<size_t>(frame)];
        }
    }
    return result;
}

LocalPoseMatrixVector RgbdLocalPoseRefiner::GuardRouteCorrections(
    const LocalPosePointVector& framePivots,
    const RgbdLocalPoseWindowVector& windows,
    const LocalPoseMatrixVector& proposedCorrections,
    std::vector<int>* supportWindows,
    RgbdLocalPoseRouteReport* report) const {
    RgbdLocalPoseRouteReport localReport;
    localReport.windows_total = static_cast<int>(windows.size());

    std::vector<float> beforeResiduals;
    std::vector<float> afterResiduals;
    std::vector<float> pairedImprovements;
    std::vector<float> pairedImprovementRatios;
    beforeResiduals.reserve(windows.size());
    afterResiduals.reserve(windows.size());
    for (const RgbdLocalPoseWindow& window : windows) {
        if (!window.report.accepted) continue;
        ++localReport.windows_accepted;
        beforeResiduals.push_back(window.report.median_before_m);
        afterResiduals.push_back(window.report.median_after_m);
        if (std::isfinite(window.report.median_before_m) &&
            std::isfinite(window.report.median_after_m)) {
            const float gain = window.report.median_before_m -
                               window.report.median_after_m;
            pairedImprovements.push_back(gain);
            if (window.report.median_before_m > 1e-6f) {
                pairedImprovementRatios.push_back(
                    gain / window.report.median_before_m);
            }
        }
    }
    localReport.accepted_window_ratio = static_cast<float>(
        localReport.windows_accepted) / static_cast<float>(
        std::max(1, localReport.windows_total));
    localReport.median_before_m = Quantile(beforeResiduals, 0.50f);
    localReport.median_after_m = Quantile(afterResiduals, 0.50f);
    const float improvement = Quantile(pairedImprovements, 0.50f);
    localReport.residual_improvement_ratio =
        Quantile(pairedImprovementRatios, 0.50f);
    if (!std::isfinite(localReport.residual_improvement_ratio)) {
        localReport.residual_improvement_ratio = 0.0f;
    }

    std::vector<float> displacements;
    std::vector<float> rotations;
    const bool validSizes =
        proposedCorrections.size() == framePivots.size() &&
        (!supportWindows || supportWindows->size() == framePivots.size());
    if (validSizes) {
        displacements.reserve(framePivots.size());
        rotations.reserve(framePivots.size());
        for (size_t index = 0; index < framePivots.size(); ++index) {
            const bool supported = !supportWindows ||
                (*supportWindows)[index] > 0;
            if (!supported) continue;
            ++localReport.frames_supported;
            displacements.push_back((
                Apply(proposedCorrections[index], framePivots[index]) -
                framePivots[index]).norm());
            rotations.push_back(RotationDegrees(
                proposedCorrections[index]));
        }
    }
    localReport.supported_frame_ratio = static_cast<float>(
        localReport.frames_supported) / static_cast<float>(
        std::max<size_t>(1, framePivots.size()));
    localReport.correction_p90_m = Quantile(displacements, 0.90f);
    localReport.rotation_p90_deg = Quantile(rotations, 0.90f);

    const float minimumImprovementRatio = std::max(
        0.0f, mConfig.route_min_improvement_ratio);
    float requiredImprovement = std::max(
        0.0f, mConfig.route_min_improvement_m);
    if (minimumImprovementRatio > 0.0f &&
        std::isfinite(localReport.median_before_m) &&
        localReport.median_before_m > 0.0f) {
        requiredImprovement = std::min(
            requiredImprovement,
            minimumImprovementRatio * localReport.median_before_m);
    }

    if (!mConfig.route_guard_enabled) {
        localReport.route_accepted = validSizes;
    } else {
        localReport.route_accepted =
            validSizes && localReport.frames_supported > 0 &&
            std::isfinite(improvement) &&
            improvement >= requiredImprovement &&
            localReport.residual_improvement_ratio >=
                minimumImprovementRatio &&
            (localReport.accepted_window_ratio >= std::max(
                 0.0f, mConfig.route_min_accepted_window_ratio) ||
             localReport.supported_frame_ratio >= std::max(
                 0.0f, mConfig.route_min_supported_frame_ratio)) &&
            localReport.correction_p90_m <= std::max(
                0.01f, mConfig.route_max_displacement_p90_m) &&
            localReport.rotation_p90_deg <= std::max(
                0.1f, mConfig.route_max_rotation_p90_deg);
    }

    if (report) *report = localReport;
    if (localReport.route_accepted) return proposedCorrections;

    if (mConfig.segmented_guard_enabled && validSizes &&
        !framePivots.empty()) {
        RgbdLocalPoseWindowVector ordered = windows;
        std::sort(ordered.begin(), ordered.end(),
            [](const RgbdLocalPoseWindow& left,
               const RgbdLocalPoseWindow& right) {
                return left.center < right.center;
            });

        const auto safeWindow = [&](const RgbdLocalPoseWindow& window) {
            const float before = window.report.median_before_m;
            const float after = window.report.median_after_m;
            const float gain = before - after;
            const float ratio = std::isfinite(before) && before > 1e-6f
                ? gain / before : 0.0f;
            return window.report.accepted &&
                std::isfinite(gain) &&
                gain >= std::max(0.0f,
                    mConfig.segment_min_improvement_m) &&
                ratio >= std::max(0.0f,
                    mConfig.segment_min_improvement_ratio) &&
                window.report.correction_displacement_m <= std::max(
                    0.01f, mConfig.segment_max_displacement_m) &&
                window.report.correction_rotation_deg <= std::max(
                    0.1f, mConfig.segment_max_rotation_deg);
        };

        LocalPoseMatrixVector segmented(
            framePivots.size(), Eigen::Matrix4f::Identity());
        std::vector<int> segmentedSupport(framePivots.size(), 0);
        RgbdLocalPoseWindowVector group;
        const int maximumCenterGap = std::max(
            2, 2 * std::max(1, mConfig.window_step));

        const auto commitGroup = [&]() {
            if (group.size() < static_cast<size_t>(
                    std::max(1, mConfig.segment_min_windows))) {
                group.clear();
                return;
            }
            std::vector<int> localSupport;
            LocalPoseMatrixVector local = BlendCorrections(
                framePivots, group, &localSupport);
            const int padding = std::max(
                1, std::max(1, mConfig.window_step) / 2);
            const int begin = std::max(
                0, group.front().center - padding);
            const int end = std::min(
                static_cast<int>(framePivots.size()),
                group.back().center + padding + 1);
            const int taper = std::max(
                1, mConfig.segment_taper_keyframes);
            int committedFrames = 0;
            for (int frame = begin; frame < end; ++frame) {
                if (localSupport[static_cast<size_t>(frame)] <= 0) continue;
                const float left = static_cast<float>(frame - begin) /
                                   static_cast<float>(taper);
                const float right = static_cast<float>(end - 1 - frame) /
                                    static_cast<float>(taper);
                const float blend = std::min(
                    1.0f, std::min(left, right));
                if (blend <= 1e-4f) continue;
                Eigen::Matrix4f correction = ScaleCorrectionAtPivot(
                    local[static_cast<size_t>(frame)],
                    framePivots[static_cast<size_t>(frame)], blend);
                correction = CapCorrection(
                    correction,
                    framePivots[static_cast<size_t>(frame)],
                    std::max(0.01f, mConfig.segment_max_displacement_m),
                    std::max(0.1f, mConfig.segment_max_rotation_deg) *
                        kPi / 180.0f);
                segmented[static_cast<size_t>(frame)] = correction;
                segmentedSupport[static_cast<size_t>(frame)] =
                    localSupport[static_cast<size_t>(frame)];
                ++committedFrames;
            }
            if (committedFrames > 0) {
                ++localReport.segments_accepted;
                localReport.segment_windows_accepted +=
                    static_cast<int>(group.size());
                localReport.segment_frames_supported += committedFrames;
            }
            group.clear();
        };

        for (const RgbdLocalPoseWindow& window : ordered) {
            if (!safeWindow(window)) {
                commitGroup();
                continue;
            }
            bool consistent = true;
            if (!group.empty()) {
                const RgbdLocalPoseWindow& previous = group.back();
                const Eigen::Vector3f pivot = 0.5f * (
                    previous.pivot + window.pivot);
                consistent =
                    window.center - previous.center <= maximumCenterGap &&
                    CorrectionTransitionDisplacement(
                        previous.correction, window.correction, pivot) <=
                        std::max(0.005f,
                            mConfig.segment_max_transition_m) &&
                    CorrectionTransitionRotation(
                        previous.correction, window.correction) <=
                        std::max(0.05f,
                            mConfig.segment_max_transition_deg);
            }
            if (!consistent) commitGroup();
            group.push_back(window);
        }
        commitGroup();

        if (localReport.segments_accepted > 0 &&
            localReport.segment_frames_supported > 0) {
            localReport.segmented_fallback_accepted = true;
            if (supportWindows) *supportWindows = segmentedSupport;
            if (report) *report = localReport;
            return segmented;
        }
    }

    if (supportWindows) supportWindows->assign(framePivots.size(), 0);
    if (report) *report = localReport;
    return LocalPoseMatrixVector(
        framePivots.size(), Eigen::Matrix4f::Identity());
}

LocalPoseMatrixVector RgbdLocalPoseRefiner::RefineFramePoseGraph(
    const std::vector<LocalPosePointVector>& framePoints,
    const LocalPosePointVector& framePivots,
    const LocalPoseMatrixVector& initialCorrections,
    const std::vector<int>& initialSupport,
    std::vector<int>* supportFrames,
    RgbdFramePoseGraphReport* report) const {
    using Matrix6d = Eigen::Matrix<double, 6, 6>;
    using Vector6d = Eigen::Matrix<double, 6, 1>;
    using Matrix12d = Eigen::Matrix<double, 12, 12>;
    using Vector12d = Eigen::Matrix<double, 12, 1>;

    enum class PairRejection {
        None,
        Matches,
        Overlap,
        Residual,
        Rank
    };

    struct FrameLinearization {
        Matrix6d hessian = Matrix6d::Zero();
        Vector6d gradient = Vector6d::Zero();
        int matches = 0;
        int rank = 0;
        float median_residual_m =
            std::numeric_limits<float>::infinity();
        bool supported = false;
    };

    struct FramePairLinearization {
        Matrix12d hessian = Matrix12d::Zero();
        Vector12d gradient = Vector12d::Zero();
        int matches = 0;
        int rank = 0;
        float symmetric_overlap = 0.0f;
        PairRejection rejection = PairRejection::Matches;
        float median_residual_m =
            std::numeric_limits<float>::infinity();
        bool supported = false;
    };

    struct PairLinearizationOptions {
        PairLinearizationOptions(bool enabledValue,
                                 int minimumMatchesValue,
                                 float maximumDistanceValue,
                                 float huberValue,
                                 float trimQuantileValue,
                                 float maximumMedianResidualValue,
                                 float minimumSymmetricOverlapValue)
            : enabled(enabledValue),
              minimum_matches(minimumMatchesValue),
              maximum_distance_m(maximumDistanceValue),
              huber_m(huberValue),
              trim_quantile(trimQuantileValue),
              maximum_median_residual_m(maximumMedianResidualValue),
              minimum_symmetric_overlap(minimumSymmetricOverlapValue) {}

        bool enabled = false;
        int minimum_matches = 0;
        float maximum_distance_m = 0.0f;
        float huber_m = 0.0f;
        float trim_quantile = 1.0f;
        float maximum_median_residual_m = 0.0f;
        float minimum_symmetric_overlap = 0.0f;
    };

    struct FrameEdge {
        size_t left = 0;
        size_t right = 0;
        bool endpoint = false;
    };

    struct CorrectedFrameGeometry {
        LocalPosePointVector points;
        LocalPosePointVector normals;
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud;
        std::shared_ptr<pcl::KdTreeFLANN<pcl::PointXYZ>> tree;
    };

    RgbdFramePoseGraphReport localReport;
    const size_t frameCount = std::min(
        framePoints.size(), framePivots.size());
    localReport.frames_total = static_cast<int>(frameCount);

    LocalPoseMatrixVector fallback(
        frameCount, Eigen::Matrix4f::Identity());
    if (initialCorrections.size() == frameCount) {
        for (size_t index = 0; index < frameCount; ++index) {
            if (initialCorrections[index].allFinite()) {
                fallback[index] = initialCorrections[index];
            }
        }
    }
    std::vector<int> fallbackSupport(frameCount, 0);
    if (initialSupport.size() == frameCount) {
        fallbackSupport = initialSupport;
    }
    if (supportFrames) *supportFrames = fallbackSupport;
    const bool hasUnaryTarget = IsReady();
    const bool relativeGeometryRequested =
        (mConfig.frame_pose_graph_pairwise_enabled &&
         mConfig.frame_pose_graph_pairwise_regularization > 0.0f) ||
        (mConfig.frame_pose_graph_loop_enabled &&
         mConfig.frame_pose_graph_loop_regularization > 0.0f);
    if (!mConfig.enabled || !mConfig.frame_pose_graph_enabled ||
        (!hasUnaryTarget && !relativeGeometryRequested) || frameCount < 3) {
        if (report) *report = localReport;
        return fallback;
    }
    localReport.attempted = true;
    localReport.self_consistency_only = !hasUnaryTarget;

    const float maximumDistance = std::max(
        0.03f, std::min(mConfig.maximum_correspondence_m,
            mConfig.frame_pose_graph_max_correspondence_m));
    const float huber = std::max(
        0.003f, mConfig.frame_pose_graph_huber_m);
    const float trimQuantile = std::max(
        0.30f, std::min(1.0f,
            mConfig.frame_pose_graph_trim_quantile));
    const int minimumMatches = std::max(
        6, mConfig.frame_pose_graph_min_matches);
    const int minimumRank = std::max(
        1, std::min(6, mConfig.minimum_point_to_plane_rank));
    const double minimumEigenRatio = std::max(
        1e-8, static_cast<double>(
            mConfig.point_to_plane_min_eigen_ratio));
    const double pairwiseWeight = std::max(
        0.0, static_cast<double>(
            mConfig.frame_pose_graph_pairwise_regularization));
    const bool usePairwiseGeometry =
        mConfig.frame_pose_graph_pairwise_enabled && pairwiseWeight > 0.0;
    const float pairwiseMaximumDistance = std::max(
        0.03f, mConfig.frame_pose_graph_pairwise_max_correspondence_m);
    const float pairwiseHuber = std::max(
        0.003f, mConfig.frame_pose_graph_pairwise_huber_m);
    const float pairwiseTrimQuantile = std::max(
        0.30f, std::min(1.0f,
            mConfig.frame_pose_graph_pairwise_trim_quantile));
    const int pairwiseMinimumMatches = std::max(
        12, mConfig.frame_pose_graph_pairwise_min_matches);
    const float pairwiseMaximumMedianResidual = std::max(
        0.005f,
        mConfig.frame_pose_graph_pairwise_max_median_residual_m);
    const double loopWeight = std::max(
        0.0, static_cast<double>(
            mConfig.frame_pose_graph_loop_regularization));
    const bool useLoopGeometry =
        mConfig.frame_pose_graph_loop_enabled && loopWeight > 0.0;
    const int loopMinimumTemporalSeparation = std::max(
        3, mConfig.frame_pose_graph_loop_min_temporal_separation);
    const int loopMaximumEdgesPerFrame = std::max(
        1, mConfig.frame_pose_graph_loop_max_edges_per_frame);
    const float loopSearchRadius = std::max(
        0.10f, mConfig.frame_pose_graph_loop_search_radius_m);
    const bool useEndpointLoops = useLoopGeometry &&
        mConfig.frame_pose_graph_loop_endpoint_enabled;
    const int endpointBandFrames = std::max(
        1, mConfig.frame_pose_graph_loop_endpoint_band_frames);
    const float endpointSearchRadius = std::max(
        loopSearchRadius,
        mConfig.frame_pose_graph_loop_endpoint_search_radius_m);
    const float endpointMaximumYaw = std::max(
        0.0f, mConfig.frame_pose_graph_loop_endpoint_max_yaw_deg) *
        kPi / 180.0f;
    const int loopSubmapRadius = std::max(
        0, mConfig.frame_pose_graph_loop_submap_radius_frames);
    const float loopSubmapVoxel = std::max(
        0.02f, mConfig.frame_pose_graph_loop_submap_voxel_m);
    const int loopSubmapMaximumPoints = std::max(
        200, mConfig.frame_pose_graph_loop_submap_max_points);
    const int loopMinimumMatches = std::max(
        20, mConfig.frame_pose_graph_loop_min_matches);
    const float loopMaximumDistance = std::max(
        0.03f, mConfig.frame_pose_graph_loop_max_correspondence_m);
    const float loopHuber = std::max(
        0.003f, mConfig.frame_pose_graph_loop_huber_m);
    const float loopTrimQuantile = std::max(
        0.30f, std::min(1.0f,
            mConfig.frame_pose_graph_loop_trim_quantile));
    const float loopMaximumMedianResidual = std::max(
        0.005f,
        mConfig.frame_pose_graph_loop_max_median_residual_m);
    const float loopMinimumSymmetricOverlap = std::max(
        0.01f, std::min(1.0f,
            mConfig.frame_pose_graph_loop_min_symmetric_overlap));

    const PairLinearizationOptions adjacentOptions = {
        usePairwiseGeometry,
        pairwiseMinimumMatches,
        pairwiseMaximumDistance,
        pairwiseHuber,
        pairwiseTrimQuantile,
        pairwiseMaximumMedianResidual,
        0.0f};
    const PairLinearizationOptions loopOptions = {
        useLoopGeometry,
        loopMinimumMatches,
        loopMaximumDistance,
        loopHuber,
        loopTrimQuantile,
        loopMaximumMedianResidual,
        loopMinimumSymmetricOverlap};

    std::vector<LocalPosePointVector> frameNormals(frameCount);
    const auto estimateFrameNormals = [&](
        const LocalPosePointVector& points) {
        LocalPosePointVector normals(
            points.size(), Eigen::Vector3f::Zero());
        if (points.size() < 6) return normals;
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(
            new pcl::PointCloud<pcl::PointXYZ>());
        cloud->reserve(points.size());
        for (const Eigen::Vector3f& point : points) {
            cloud->push_back(pcl::PointXYZ(
                point.x(), point.y(), point.z()));
        }
        pcl::KdTreeFLANN<pcl::PointXYZ> tree;
        tree.setInputCloud(cloud);
        const int requestedNeighbors = std::max(
            6, mConfig.normal_neighbors);
        std::vector<int> indices(
            static_cast<size_t>(requestedNeighbors));
        std::vector<float> squared(
            static_cast<size_t>(requestedNeighbors));
        for (size_t index = 0; index < points.size(); ++index) {
            const int found = tree.nearestKSearch(
                (*cloud)[index], requestedNeighbors, indices, squared);
            if (found < 6) continue;
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            for (int ordinal = 0; ordinal < found; ++ordinal) {
                center += points[static_cast<size_t>(
                    indices[static_cast<size_t>(ordinal)])].cast<double>();
            }
            center /= static_cast<double>(found);
            Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
            for (int ordinal = 0; ordinal < found; ++ordinal) {
                const Eigen::Vector3d offset = points[static_cast<size_t>(
                    indices[static_cast<size_t>(ordinal)])].cast<double>() -
                    center;
                covariance.noalias() += offset * offset.transpose();
            }
            covariance /= static_cast<double>(found);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(
                covariance);
            if (spectrum.info() != Eigen::Success) continue;
            const Eigen::Vector3d eigenvalues =
                spectrum.eigenvalues().cwiseMax(0.0);
            const double sum = eigenvalues.sum();
            const double curvature = sum > 1e-12
                ? eigenvalues.x() / sum
                : std::numeric_limits<double>::infinity();
            const Eigen::Vector3d candidate =
                spectrum.eigenvectors().col(0);
            if (!std::isfinite(curvature) ||
                curvature > static_cast<double>(std::max(
                    0.001f, mConfig.maximum_normal_curvature)) ||
                !candidate.allFinite() || candidate.norm() < 0.9) {
                continue;
            }
            normals[index] = candidate.cast<float>().normalized();
        }
        return normals;
    };
    if (usePairwiseGeometry || useLoopGeometry) {
        for (size_t index = 0; index < frameCount; ++index) {
            frameNormals[index] = estimateFrameNormals(framePoints[index]);
        }
    }

    const auto buildCorrectedFrameGeometry = [&]
        (const std::vector<LocalPosePointVector>& pointSets,
         const std::vector<LocalPosePointVector>& normalSets,
         const LocalPoseMatrixVector& corrections,
         LocalPosePointVector& correctedPivots) {
        std::vector<CorrectedFrameGeometry> geometry(frameCount);
        if (pointSets.size() != frameCount ||
            normalSets.size() != frameCount) {
            return geometry;
        }
        correctedPivots.assign(frameCount, Eigen::Vector3f::Zero());
        for (size_t index = 0; index < frameCount; ++index) {
            correctedPivots[index] = Apply(
                corrections[index], framePivots[index]);
            geometry[index].points = TransformPoints(
                pointSets[index], corrections[index]);
            geometry[index].normals.assign(
                geometry[index].points.size(), Eigen::Vector3f::Zero());
            const Eigen::Matrix3f rotation =
                corrections[index].block<3, 3>(0, 0);
            for (size_t point = 0;
                 point < normalSets[index].size(); ++point) {
                const Eigen::Vector3f& normal = normalSets[index][point];
                if (normal.squaredNorm() > 0.5f) {
                    geometry[index].normals[point] =
                        (rotation * normal).normalized();
                }
            }
            geometry[index].cloud.reset(
                new pcl::PointCloud<pcl::PointXYZ>());
            geometry[index].cloud->reserve(
                geometry[index].points.size());
            for (const Eigen::Vector3f& point : geometry[index].points) {
                geometry[index].cloud->push_back(pcl::PointXYZ(
                    point.x(), point.y(), point.z()));
            }
            geometry[index].tree = std::make_shared<
                pcl::KdTreeFLANN<pcl::PointXYZ>>();
            if (!geometry[index].cloud->empty()) {
                geometry[index].tree->setInputCloud(
                    geometry[index].cloud);
            }
        }
        return geometry;
    };

    const auto linearizeFramePair = [&]
        (size_t left, size_t right,
         const std::vector<CorrectedFrameGeometry>& geometry,
         const LocalPosePointVector& correctedPivots,
         const PairLinearizationOptions& options) {
        FramePairLinearization result;
        if (!options.enabled || left >= frameCount ||
            right >= frameCount || left == right ||
            geometry[left].points.size() <
                static_cast<size_t>(options.minimum_matches) ||
            geometry[right].points.size() <
                static_cast<size_t>(options.minimum_matches) ||
            !geometry[left].tree || !geometry[right].tree) {
            return result;
        }
        const CorrespondenceSet leftToRight = FindUniqueCorrespondences(
            geometry[left].points, *geometry[right].tree,
            options.maximum_distance_m);
        const CorrespondenceSet rightToLeft = FindUniqueCorrespondences(
            geometry[right].points, *geometry[left].tree,
            options.maximum_distance_m);
        std::vector<float> candidateDistances = leftToRight.distances;
        candidateDistances.insert(candidateDistances.end(),
            rightToLeft.distances.begin(), rightToLeft.distances.end());
        if (candidateDistances.size() <
            static_cast<size_t>(options.minimum_matches)) {
            return result;
        }
        result.rejection = PairRejection::Overlap;
        const float leftOverlap = static_cast<float>(
            leftToRight.distances.size()) / static_cast<float>(
                std::max<size_t>(1, geometry[left].points.size()));
        const float rightOverlap = static_cast<float>(
            rightToLeft.distances.size()) / static_cast<float>(
                std::max<size_t>(1, geometry[right].points.size()));
        result.symmetric_overlap = std::min(leftOverlap, rightOverlap);
        if (result.symmetric_overlap < options.minimum_symmetric_overlap) {
            return result;
        }
        result.rejection = PairRejection::Residual;
        const float cutoff = Quantile(
            candidateDistances, options.trim_quantile);
        std::vector<float> residuals;
        residuals.reserve(candidateDistances.size());
        const auto accumulateDirection = [&]
            (size_t sourceNode, size_t targetNode,
             const CorrespondenceSet& correspondences) {
            for (size_t ordinal = 0;
                 ordinal < correspondences.distances.size(); ++ordinal) {
                const float distance = correspondences.distances[ordinal];
                if (!std::isfinite(distance) || distance > cutoff) continue;
                const size_t sourceIndex = static_cast<size_t>(
                    correspondences.source_indices[ordinal]);
                const size_t targetIndex = static_cast<size_t>(
                    correspondences.target_indices[ordinal]);
                if (sourceIndex >= geometry[sourceNode].points.size() ||
                    targetIndex >= geometry[targetNode].points.size() ||
                    targetIndex >= geometry[targetNode].normals.size()) {
                    continue;
                }
                const Eigen::Vector3f& source =
                    geometry[sourceNode].points[sourceIndex];
                const Eigen::Vector3f& target =
                    geometry[targetNode].points[targetIndex];
                const Eigen::Vector3f& normal =
                    geometry[targetNode].normals[targetIndex];
                if (!source.allFinite() || !target.allFinite() ||
                    !normal.allFinite() || normal.squaredNorm() < 0.5f) {
                    continue;
                }
                const Eigen::Vector3f difference = source - target;
                const double residual = static_cast<double>(
                    normal.dot(difference));
                if (!std::isfinite(residual)) continue;
                const double absoluteResidual = std::abs(residual);
                const double weight = absoluteResidual > options.huber_m
                    ? static_cast<double>(options.huber_m) /
                        std::max(1e-9, absoluteResidual)
                    : 1.0;
                Vector6d sourceJacobian;
                sourceJacobian.head<3>() = (
                    source - correctedPivots[sourceNode]).cross(normal)
                    .cast<double>();
                sourceJacobian.tail<3>() = normal.cast<double>();
                Vector6d targetJacobian;
                targetJacobian.head<3>() = (
                    normal.cross(difference) -
                    (target - correctedPivots[targetNode]).cross(normal))
                    .cast<double>();
                targetJacobian.tail<3>() = -normal.cast<double>();
                Vector12d jacobian = Vector12d::Zero();
                const int sourceOffset = sourceNode == left ? 0 : 6;
                const int targetOffset = targetNode == left ? 0 : 6;
                jacobian.segment<6>(sourceOffset) = sourceJacobian;
                jacobian.segment<6>(targetOffset) = targetJacobian;
                result.hessian.noalias() +=
                    weight * jacobian * jacobian.transpose();
                result.gradient.noalias() +=
                    weight * jacobian * residual;
                residuals.push_back(static_cast<float>(absoluteResidual));
            }
        };
        accumulateDirection(left, right, leftToRight);
        accumulateDirection(right, left, rightToLeft);
        result.matches = static_cast<int>(residuals.size());
        result.median_residual_m = Quantile(residuals, 0.50f);
        const int requiredNormals = std::max(
            options.minimum_matches,
            static_cast<int>(std::ceil(
                std::max(0.15f,
                    0.5f * mConfig.minimum_normal_match_ratio) *
                static_cast<float>(candidateDistances.size()))));
        if (result.matches < requiredNormals ||
            !std::isfinite(result.median_residual_m) ||
            result.median_residual_m >
                options.maximum_median_residual_m) {
            return result;
        }
        result.rejection = PairRejection::Rank;

        Eigen::SelfAdjointEigenSolver<Matrix12d> spectrum(result.hessian);
        if (spectrum.info() != Eigen::Success) return result;
        const double maximumEigenvalue =
            spectrum.eigenvalues().maxCoeff();
        if (!std::isfinite(maximumEigenvalue) ||
            maximumEigenvalue <= 1e-9) {
            return result;
        }
        Matrix12d projectedHessian = Matrix12d::Zero();
        Vector12d projectedGradient = Vector12d::Zero();
        // A binary rigid-registration edge can constrain at most six
        // relative modes. Keeping only its six strongest observable
        // directions prevents numerical leakage into the common-map gauge.
        for (int dimension = 11; dimension >= 0 && result.rank < 6;
             --dimension) {
            const double eigenvalue = spectrum.eigenvalues()[dimension];
            if (eigenvalue <= maximumEigenvalue * minimumEigenRatio) break;
            const Vector12d direction =
                spectrum.eigenvectors().col(dimension);
            projectedHessian.noalias() +=
                eigenvalue * direction * direction.transpose();
            projectedGradient.noalias() += direction *
                direction.dot(result.gradient);
            ++result.rank;
        }
        if (result.rank < minimumRank) return result;
        const double scale = projectedHessian.trace() /
            static_cast<double>(std::max(1, result.rank));
        if (!std::isfinite(scale) || scale <= 1e-9) return result;
        const double confidence = std::min(
            1.0, static_cast<double>(result.matches) /
                static_cast<double>(2 * options.minimum_matches));
        result.hessian = confidence * projectedHessian / scale;
        result.gradient = confidence * projectedGradient / scale;
        result.supported = result.hessian.allFinite() &&
            result.gradient.allFinite();
        if (result.supported) result.rejection = PairRejection::None;
        return result;
    };

    const auto buildLoopCandidates = [&]
        (const LocalPosePointVector& correctedPivots) {
        struct RankedCandidate {
            float distance = std::numeric_limits<float>::infinity();
            size_t left = 0;
            size_t right = 0;
            bool endpoint = false;
        };
        std::vector<RankedCandidate> endpointRanked;
        std::vector<RankedCandidate> ranked;
        if (!useLoopGeometry || correctedPivots.size() != frameCount) {
            return std::vector<FrameEdge>();
        }

        // Keep a small band at both route ends so the actual last frame does
        // not have to be the one with the best viewpoint. This band is only
        // allowed to search farther than the ordinary radius; it is still
        // subject to the strict symmetric RGB-D verification below.
        const bool routeEndpointGap = frameCount > 2 &&
            correctedPivots.front().allFinite() &&
            correctedPivots.back().allFinite() &&
            (correctedPivots.back() - correctedPivots.front()).norm() >
                loopSearchRadius;
        if (useEndpointLoops && routeEndpointGap) {
            const size_t band = std::min(
                static_cast<size_t>(endpointBandFrames), frameCount / 2);
            const size_t rightBegin = frameCount - band;
            for (size_t left = 0; left < band; ++left) {
                if (!correctedPivots[left].allFinite()) continue;
                for (size_t right = rightBegin; right < frameCount; ++right) {
                    if (right - left < static_cast<size_t>(
                            loopMinimumTemporalSeparation) ||
                        !correctedPivots[right].allFinite()) {
                        continue;
                    }
                    const float distance = (
                        correctedPivots[right] - correctedPivots[left]).norm();
                    if (!std::isfinite(distance) ||
                        distance <= loopSearchRadius ||
                        distance > endpointSearchRadius) {
                        continue;
                    }
                    endpointRanked.push_back({distance, left, right, true});
                }
            }
        }
        for (size_t right = 0; right < frameCount; ++right) {
            if (!correctedPivots[right].allFinite()) continue;
            for (size_t left = 0; left < right; ++left) {
                if (right - left < static_cast<size_t>(
                        loopMinimumTemporalSeparation) ||
                    !correctedPivots[left].allFinite()) {
                    continue;
                }
                const float distance = (
                    correctedPivots[right] - correctedPivots[left]).norm();
                if (!std::isfinite(distance) ||
                    distance > loopSearchRadius) {
                    continue;
                }
                ranked.push_back({distance, left, right, false});
            }
        }
        const auto rankedOrder = [](const RankedCandidate& left,
                                    const RankedCandidate& right) {
            if (left.distance != right.distance) {
                return left.distance < right.distance;
            }
            if (left.left != right.left) return left.left < right.left;
            return left.right < right.right;
        };
        std::sort(endpointRanked.begin(), endpointRanked.end(), rankedOrder);
        std::sort(ranked.begin(), ranked.end(), rankedOrder);
        std::vector<int> degree(frameCount, 0);
        std::vector<FrameEdge> selected;
        std::set<std::pair<size_t, size_t>> selectedPairs;
        selected.reserve(std::min(
            endpointRanked.size() + ranked.size(),
            frameCount * static_cast<size_t>(
                loopMaximumEdgesPerFrame)));
        const auto appendCandidate = [&](const RankedCandidate& candidate) {
            const size_t left = candidate.left;
            const size_t right = candidate.right;
            if (degree[left] >= loopMaximumEdgesPerFrame ||
                degree[right] >= loopMaximumEdgesPerFrame) {
                return;
            }
            if (!selectedPairs.insert({left, right}).second) return;
            FrameEdge edge;
            edge.left = left;
            edge.right = right;
            edge.endpoint = candidate.endpoint;
            selected.push_back(edge);
            ++degree[left];
            ++degree[right];
        };
        for (const auto& candidate : endpointRanked) {
            appendCandidate(candidate);
        }
        for (const auto& candidate : ranked) {
            appendCandidate(candidate);
        }
        return selected;
    };

    const auto buildLoopSubmaps = [&]
        (const std::vector<FrameEdge>& candidates,
         std::vector<LocalPosePointVector>& pointSets,
         std::vector<LocalPosePointVector>& normalSets) {
        pointSets.assign(frameCount, LocalPosePointVector());
        normalSets.assign(frameCount, LocalPosePointVector());
        std::vector<uint8_t> active(frameCount, 0);
        for (const FrameEdge& edge : candidates) {
            if (edge.left < frameCount) active[edge.left] = 1;
            if (edge.right < frameCount) active[edge.right] = 1;
        }
        for (size_t center = 0; center < frameCount; ++center) {
            if (!active[center]) continue;
            const int begin = std::max(
                0, static_cast<int>(center) - loopSubmapRadius);
            const int end = std::min(
                static_cast<int>(frameCount),
                static_cast<int>(center) + loopSubmapRadius + 1);
            LocalPosePointVector combined;
            size_t reserve = 0;
            for (int index = begin; index < end; ++index) {
                reserve += framePoints[static_cast<size_t>(index)].size();
            }
            combined.reserve(reserve);
            for (int index = begin; index < end; ++index) {
                const LocalPosePointVector& points =
                    framePoints[static_cast<size_t>(index)];
                combined.insert(
                    combined.end(), points.begin(), points.end());
            }
            pointSets[center] = DownsampleDeterministic(
                combined, loopSubmapVoxel, loopSubmapMaximumPoints);
            normalSets[center] = estimateFrameNormals(pointSets[center]);
        }
    };

    const auto correctionState = [&](
        const Eigen::Matrix4f& correction,
        const Eigen::Vector3f& pivot) {
        Vector6d state = Vector6d::Zero();
        state.head<3>() = RotationVector(
            correction.block<3, 3>(0, 0)).cast<double>();
        state.tail<3>() = (
            Apply(correction, pivot) - pivot).cast<double>();
        return state;
    };

    const auto linearizeFrame = [&](
        const LocalPosePointVector& points,
        const Eigen::Vector3f& pivot,
        const Eigen::Matrix4f& correction) {
        FrameLinearization result;
        if (!hasUnaryTarget ||
            points.size() < static_cast<size_t>(minimumMatches) ||
            !pivot.allFinite() || !correction.allFinite()) {
            return result;
        }
        const LocalPosePointVector transformed = TransformPoints(
            points, correction);
        const CorrespondenceSet correspondences = FindUniqueCorrespondences(
            transformed, mTree, maximumDistance);
        if (correspondences.distances.size() <
            static_cast<size_t>(minimumMatches)) {
            return result;
        }
        const float cutoff = Quantile(
            correspondences.distances, trimQuantile);
        const Eigen::Vector3f correctedPivot = Apply(correction, pivot);
        std::vector<float> residuals;
        residuals.reserve(correspondences.distances.size());
        for (size_t ordinal = 0;
             ordinal < correspondences.distances.size(); ++ordinal) {
            const float distance = correspondences.distances[ordinal];
            if (!std::isfinite(distance) || distance > cutoff) continue;
            Eigen::Vector3f normal;
            const int targetIndex =
                correspondences.target_indices[ordinal];
            if (!TargetNormal(targetIndex, normal)) continue;
            const int sourceIndex =
                correspondences.source_indices[ordinal];
            const Eigen::Vector3f& source = transformed[
                static_cast<size_t>(sourceIndex)];
            const pcl::PointXYZ& targetPoint = (*mTarget)[
                static_cast<size_t>(targetIndex)];
            const Eigen::Vector3f target(
                targetPoint.x, targetPoint.y, targetPoint.z);
            const double residual = static_cast<double>(
                normal.dot(source - target));
            if (!std::isfinite(residual)) continue;
            const double absoluteResidual = std::abs(residual);
            const double weight = absoluteResidual > huber
                ? static_cast<double>(huber) /
                    std::max(1e-9, absoluteResidual)
                : 1.0;
            Vector6d jacobian;
            jacobian.head<3>() = (
                source - correctedPivot).cross(normal).cast<double>();
            jacobian.tail<3>() = normal.cast<double>();
            result.hessian.noalias() +=
                weight * jacobian * jacobian.transpose();
            result.gradient.noalias() +=
                weight * jacobian * residual;
            residuals.push_back(static_cast<float>(absoluteResidual));
        }
        result.matches = static_cast<int>(residuals.size());
        result.median_residual_m = Quantile(residuals, 0.50f);
        const int requiredNormals = std::max(
            minimumMatches,
            static_cast<int>(std::ceil(
                std::max(0.10f, mConfig.minimum_normal_match_ratio) *
                static_cast<float>(correspondences.distances.size()))));
        if (result.matches < requiredNormals) return result;

        Eigen::SelfAdjointEigenSolver<Matrix6d> spectrum(result.hessian);
        if (spectrum.info() != Eigen::Success) return result;
        const double maximumEigenvalue =
            spectrum.eigenvalues().maxCoeff();
        if (!std::isfinite(maximumEigenvalue) ||
            maximumEigenvalue <= 1e-9) {
            return result;
        }
        Matrix6d projectedHessian = Matrix6d::Zero();
        Vector6d projectedGradient = Vector6d::Zero();
        for (int dimension = 0; dimension < 6; ++dimension) {
            const double eigenvalue = spectrum.eigenvalues()[dimension];
            if (eigenvalue <= maximumEigenvalue * minimumEigenRatio) continue;
            const Vector6d direction = spectrum.eigenvectors().col(dimension);
            projectedHessian.noalias() +=
                eigenvalue * direction * direction.transpose();
            projectedGradient.noalias() += direction *
                direction.dot(result.gradient);
            ++result.rank;
        }
        if (result.rank < minimumRank) return result;

        const double scale = projectedHessian.trace() /
            static_cast<double>(std::max(1, result.rank));
        if (!std::isfinite(scale) || scale <= 1e-9) return result;
        const double confidence = std::min(
            1.0, static_cast<double>(result.matches) /
                static_cast<double>(2 * minimumMatches));
        result.hessian = confidence * projectedHessian / scale;
        result.gradient = confidence * projectedGradient / scale;
        result.supported = result.hessian.allFinite() &&
            result.gradient.allFinite();
        return result;
    };

    LocalPoseMatrixVector corrections = fallback;
    std::vector<FrameLinearization> initialLinearizations(frameCount);
    std::vector<float> initialResiduals;
    std::vector<float> initialRelativeResiduals;
    std::vector<uint8_t> initialRelativeSupport(frameCount, 0);
    initialResiduals.reserve(frameCount);
    for (size_t index = 0; index < frameCount; ++index) {
        initialLinearizations[index] = linearizeFrame(
            framePoints[index], framePivots[index], corrections[index]);
        if (initialLinearizations[index].supported) {
            initialResiduals.push_back(
            initialLinearizations[index].median_residual_m);
        }
    }
    std::vector<FrameEdge> loopEdges;
    std::vector<LocalPosePointVector> loopFramePoints;
    std::vector<LocalPosePointVector> loopFrameNormals;
    bool endpointLoopSupported = false;
    if (usePairwiseGeometry || useLoopGeometry) {
        LocalPosePointVector correctedPivots;
        const auto geometry = buildCorrectedFrameGeometry(
            framePoints, frameNormals, corrections, correctedPivots);
        if (usePairwiseGeometry) {
            localReport.pair_edges_total = static_cast<int>(frameCount - 1);
            std::vector<float> pairResiduals;
            for (size_t index = 1; index < frameCount; ++index) {
                const FramePairLinearization edge = linearizeFramePair(
                    index - 1, index, geometry, correctedPivots,
                    adjacentOptions);
                if (!edge.supported) continue;
                ++localReport.pair_edges_supported;
                localReport.pair_matches += edge.matches;
                pairResiduals.push_back(edge.median_residual_m);
                initialRelativeResiduals.push_back(edge.median_residual_m);
                initialRelativeSupport[index - 1] = 1;
                initialRelativeSupport[index] = 1;
            }
            localReport.pair_supported_edge_ratio = static_cast<float>(
                localReport.pair_edges_supported) / static_cast<float>(
                std::max(1, localReport.pair_edges_total));
            if (!pairResiduals.empty()) {
                localReport.pair_median_before_m = Quantile(
                    pairResiduals, 0.50f);
            }
        }
        if (useLoopGeometry) {
            const std::vector<FrameEdge> candidates =
                buildLoopCandidates(correctedPivots);
            localReport.loop_edges_candidates = static_cast<int>(
                candidates.size());
            buildLoopSubmaps(
                candidates, loopFramePoints, loopFrameNormals);

            // A normal loop candidate is already close in the estimated
            // trajectory, so nearest-neighbour geometry can validate it
            // directly. For a long aisle, however, the route may return to
            // the same place only after accumulating metres of drift. Seed
            // endpoint candidates with a small, path-derived yaw/translation
            // deformation and validate the result before exposing it to the
            // pose graph. The deformation is distributed over the candidate
            // interval to keep adjacent RGB-D views continuous.
            if (!hasUnaryTarget && useEndpointLoops) {
                float bestOverlap = -1.0f;
                float bestResidual = std::numeric_limits<float>::infinity();
                LocalPoseMatrixVector bestCorrections;
                bool endpointSeedApplied = false;
                const auto endpointAlignment = [&](const FrameEdge& candidate) {
                    Eigen::Matrix4f alignment = Eigen::Matrix4f::Identity();
                    if (candidate.left >= frameCount ||
                        candidate.right >= frameCount ||
                        candidate.left >= candidate.right) {
                        return alignment;
                    }
                    const auto correctedPivot = [&](size_t index) {
                        return Apply(corrections[index], framePivots[index]);
                    };
                    const Eigen::Vector3f targetPivot = correctedPivot(
                        candidate.left);
                    const Eigen::Vector3f sourcePivot = correctedPivot(
                        candidate.right);
                    const size_t tangentRadius = std::min<size_t>(
                        4, std::max<size_t>(1, (candidate.right -
                                                candidate.left) / 8));
                    const size_t leftNeighbour = candidate.left +
                        std::min(tangentRadius,
                                 frameCount - candidate.left - 1);
                    const size_t rightNeighbour = candidate.right >=
                        tangentRadius
                        ? candidate.right - tangentRadius
                        : candidate.right;
                    const Eigen::Vector3f targetTangent = correctedPivot(
                        leftNeighbour) - targetPivot;
                    const Eigen::Vector3f sourceTangent = sourcePivot -
                        correctedPivot(rightNeighbour);
                    Eigen::Vector2f targetXY(targetTangent.x(),
                                             targetTangent.y());
                    Eigen::Vector2f sourceXY(sourceTangent.x(),
                                             sourceTangent.y());
                    float yaw = 0.0f;
                    if (targetXY.norm() > 1e-4f && sourceXY.norm() > 1e-4f &&
                        targetXY.allFinite() && sourceXY.allFinite()) {
                        targetXY.normalize();
                        sourceXY.normalize();
                        const float cross = sourceXY.x() * targetXY.y() -
                            sourceXY.y() * targetXY.x();
                        const float dot = sourceXY.dot(targetXY);
                        yaw = std::atan2(cross, dot);
                        if (endpointMaximumYaw > 0.0f) {
                            yaw = std::max(-endpointMaximumYaw,
                                           std::min(endpointMaximumYaw, yaw));
                        }
                    }
                    const Eigen::Matrix3f rotation =
                        Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ())
                            .toRotationMatrix();
                    alignment.block<3, 3>(0, 0) = rotation;
                    alignment.block<3, 1>(0, 3) = targetPivot -
                        rotation * sourcePivot;
                    return alignment;
                };
                for (const FrameEdge& candidate : candidates) {
                    if (!candidate.endpoint) continue;
                    const Eigen::Matrix4f alignment = endpointAlignment(
                        candidate);
                    LocalPoseMatrixVector trial = corrections;
                    const size_t span = candidate.right - candidate.left;
                    for (size_t index = candidate.left;
                         index <= candidate.right; ++index) {
                        const float fraction = span > 0
                            ? static_cast<float>(index - candidate.left) /
                                  static_cast<float>(span)
                            : 1.0f;
                        const float yaw = std::atan2(
                            alignment(1, 0), alignment(0, 0)) * fraction;
                        Eigen::Matrix4f incremental =
                            Eigen::Matrix4f::Identity();
                        incremental.block<3, 3>(0, 0) =
                            Eigen::AngleAxisf(
                                yaw, Eigen::Vector3f::UnitZ())
                                .toRotationMatrix();
                        incremental.block<3, 1>(0, 3) = fraction *
                            alignment.block<3, 1>(0, 3);
                        trial[index] = incremental * corrections[index];
                    }
                    LocalPosePointVector trialPivots;
                    const auto trialGeometry = buildCorrectedFrameGeometry(
                        loopFramePoints, loopFrameNormals, trial,
                        trialPivots);
                    const FramePairLinearization verified =
                        linearizeFramePair(
                            candidate.left, candidate.right, trialGeometry,
                            trialPivots, loopOptions);
                    if (!verified.supported) continue;
                    const bool better = !endpointSeedApplied ||
                        verified.symmetric_overlap > bestOverlap + 1e-4f ||
                        (std::abs(verified.symmetric_overlap - bestOverlap) <=
                             1e-4f &&
                         verified.median_residual_m < bestResidual);
                    if (!better) continue;
                    bestOverlap = verified.symmetric_overlap;
                    bestResidual = verified.median_residual_m;
                    bestCorrections = std::move(trial);
                    endpointSeedApplied = true;
                }
                if (endpointSeedApplied) {
                    corrections = std::move(bestCorrections);
                    std::cout << "[RGB-D frame graph] endpoint closure seed "
                              << "validated: overlap=" << bestOverlap
                              << " residual=" << bestResidual << " m"
                              << std::endl;
                }
            }
            LocalPosePointVector loopCorrectedPivots;
            const auto loopGeometry = buildCorrectedFrameGeometry(
                loopFramePoints, loopFrameNormals, corrections,
                loopCorrectedPivots);
            std::vector<float> loopResiduals;
            for (const FrameEdge& candidate : candidates) {
                const FramePairLinearization edge = linearizeFramePair(
                    candidate.left, candidate.right, loopGeometry,
                    loopCorrectedPivots, loopOptions);
                if (!edge.supported) {
                    switch (edge.rejection) {
                    case PairRejection::Overlap:
                        ++localReport.loop_rejected_overlap;
                        break;
                    case PairRejection::Residual:
                        ++localReport.loop_rejected_residual;
                        break;
                    case PairRejection::Rank:
                        ++localReport.loop_rejected_rank;
                        break;
                    default:
                        ++localReport.loop_rejected_matches;
                        break;
                    }
                    continue;
                }
                loopEdges.push_back(candidate);
                if (candidate.endpoint) endpointLoopSupported = true;
                ++localReport.loop_edges_supported;
                localReport.loop_matches += edge.matches;
                loopResiduals.push_back(edge.median_residual_m);
                initialRelativeResiduals.push_back(edge.median_residual_m);
                initialRelativeSupport[candidate.left] = 1;
                initialRelativeSupport[candidate.right] = 1;
            }
            localReport.loop_supported_edge_ratio = static_cast<float>(
                localReport.loop_edges_supported) / static_cast<float>(
                std::max(1, localReport.loop_edges_candidates));
            if (!loopResiduals.empty()) {
                localReport.loop_median_before_m = Quantile(
                    loopResiduals, 0.50f);
            }
        }
    }
    const std::vector<float>& initialObjectiveResiduals = hasUnaryTarget
        ? initialResiduals : initialRelativeResiduals;
    localReport.median_before_m = Quantile(
        initialObjectiveResiduals, 0.50f);
    if (initialObjectiveResiduals.empty()) {
        if (report) *report = localReport;
        return fallback;
    }

    const int dimensions = static_cast<int>(6 * frameCount);
    const double identityWeight = std::max(
        0.0, static_cast<double>(
            mConfig.frame_pose_graph_identity_regularization));
    const double odometryWeight = std::max(
        0.0, static_cast<double>(
            mConfig.frame_pose_graph_odometry_regularization));
    const double accelerationWeight = std::max(
        0.0, static_cast<double>(
            mConfig.frame_pose_graph_acceleration_regularization));
    const float maximumStepDisplacement = std::max(
        0.001f, mConfig.frame_pose_graph_max_step_m);
    const float maximumStepRotation = std::max(
        0.01f, mConfig.frame_pose_graph_max_step_deg) * kPi / 180.0f;
    const int initialRelativeFrames = static_cast<int>(std::count(
        initialRelativeSupport.begin(), initialRelativeSupport.end(),
        static_cast<uint8_t>(1)));
    const float initialSupportRatio = hasUnaryTarget
        ? static_cast<float>(initialResiduals.size()) / static_cast<float>(
              std::max<size_t>(1, frameCount))
        : static_cast<float>(initialRelativeFrames) / static_cast<float>(
              std::max<size_t>(1, frameCount));
    const bool regularStrongLoopSupport =
        loopEdges.size() >= 2 &&
        localReport.loop_supported_edge_ratio >= std::max(
            0.0f,
            mConfig.frame_pose_graph_loop_min_supported_edge_ratio) &&
        initialSupportRatio >= std::max(
            0.0f,
            mConfig.frame_pose_graph_min_supported_frame_ratio);
    // A validated endpoint closure is a stronger cue than the old
    // trajectory-distance heuristic. It is allowed to relax the correction
    // envelope by itself, but only when the adjacent RGB-D graph supports
    // enough of the route to distribute the closure smoothly.
    const bool endpointStrongLoopSupport = endpointLoopSupported &&
        initialSupportRatio >= std::max(
            0.0f,
            mConfig.frame_pose_graph_min_supported_frame_ratio);
    const bool strongLoopSupport = regularStrongLoopSupport ||
        endpointStrongLoopSupport;
    localReport.loop_envelope_relaxed = strongLoopSupport;
    const float displacementEnvelope = strongLoopSupport
        ? std::max(
            mConfig.frame_pose_graph_max_displacement_p90_m,
            endpointStrongLoopSupport
                ? std::max(
                    mConfig.frame_pose_graph_loop_supported_displacement_p90_m,
                    mConfig.frame_pose_graph_loop_endpoint_displacement_p90_m)
                : mConfig.frame_pose_graph_loop_supported_displacement_p90_m)
        : mConfig.frame_pose_graph_max_displacement_p90_m;
    const float rotationEnvelopeDegrees = strongLoopSupport
        ? std::max(
            mConfig.frame_pose_graph_max_rotation_p90_deg,
            endpointStrongLoopSupport
                ? std::max(
                    mConfig.frame_pose_graph_loop_supported_rotation_p90_deg,
                    mConfig.frame_pose_graph_loop_endpoint_rotation_p90_deg)
                : mConfig.frame_pose_graph_loop_supported_rotation_p90_deg)
        : mConfig.frame_pose_graph_max_rotation_p90_deg;
    // Keep every iterate inside the same envelope used by the final graph
    // guard. Otherwise a useful smooth solution can be discarded solely
    // because its P90 correction lands just beyond the acceptance limit.
    constexpr float kGraphSafetyMargin = 0.98f;
    float maximumTotalDisplacement = std::min(
        std::max(0.01f, mConfig.maximum_correction_m),
        kGraphSafetyMargin * std::max(
            0.01f, displacementEnvelope));
    float maximumTotalRotation = std::min(
        std::max(0.1f, mConfig.maximum_rotation_deg),
        kGraphSafetyMargin * std::max(
            0.1f, rotationEnvelopeDegrees)) *
        kPi / 180.0f;
    if (endpointStrongLoopSupport) {
        // The ordinary local-pose cap (0.25 m/1.5 deg in the default
        // pipeline) is too small to absorb a long-route closure seed. This
        // larger cap is reachable only after endpoint geometry has passed
        // the symmetric overlap, residual and observability tests above.
        maximumTotalDisplacement = std::max(
            maximumTotalDisplacement,
            kGraphSafetyMargin * std::max(
                0.01f,
                mConfig.frame_pose_graph_loop_endpoint_displacement_p90_m));
        maximumTotalRotation = std::max(
            maximumTotalRotation,
            kGraphSafetyMargin * std::max(
                0.1f,
                mConfig.frame_pose_graph_loop_endpoint_rotation_p90_deg) *
                kPi / 180.0f);
    }

    for (int iteration = 0;
         iteration < std::max(1, mConfig.frame_pose_graph_iterations);
         ++iteration) {
        std::vector<FrameLinearization> linearizations(frameCount);
        std::vector<FramePairLinearization> pairLinearizations;
        std::vector<FramePairLinearization> loopLinearizations;
        std::vector<Vector6d> states(frameCount, Vector6d::Zero());
        int anchored = 0;
        for (size_t index = 0; index < frameCount; ++index) {
            linearizations[index] = linearizeFrame(
                framePoints[index], framePivots[index], corrections[index]);
            states[index] = correctionState(
                corrections[index], framePivots[index]);
            if (linearizations[index].supported) ++anchored;
        }
        if (usePairwiseGeometry) {
            LocalPosePointVector correctedPivots;
            const auto geometry = buildCorrectedFrameGeometry(
                framePoints, frameNormals, corrections, correctedPivots);
            pairLinearizations.resize(frameCount - 1);
            for (size_t index = 1; index < frameCount; ++index) {
                pairLinearizations[index - 1] = linearizeFramePair(
                    index - 1, index, geometry, correctedPivots,
                    adjacentOptions);
            }
        }
        if (!loopEdges.empty()) {
            LocalPosePointVector correctedPivots;
            const auto geometry = buildCorrectedFrameGeometry(
                loopFramePoints, loopFrameNormals, corrections,
                correctedPivots);
            loopLinearizations.resize(loopEdges.size());
            for (size_t edgeIndex = 0;
                 edgeIndex < loopEdges.size(); ++edgeIndex) {
                const FrameEdge& edge = loopEdges[edgeIndex];
                loopLinearizations[edgeIndex] = linearizeFramePair(
                    edge.left, edge.right, geometry, correctedPivots,
                    loopOptions);
            }
        }
        const int relativeEdges = static_cast<int>(std::count_if(
            pairLinearizations.begin(), pairLinearizations.end(),
            [](const FramePairLinearization& edge) {
                return edge.supported;
            })) + static_cast<int>(std::count_if(
            loopLinearizations.begin(), loopLinearizations.end(),
            [](const FramePairLinearization& edge) {
                return edge.supported;
            }));
        if (anchored == 0 && relativeEdges == 0) break;

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(frameCount * 380);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimensions);
        const auto addBlock = [&](int rowNode, int columnNode,
                                  const Matrix6d& block, double scale) {
            const int row = 6 * rowNode;
            const int column = 6 * columnNode;
            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < 6; ++j) {
                    const double value = scale * block(i, j);
                    if (std::abs(value) > 1e-14) {
                        triplets.emplace_back(row + i, column + j, value);
                    }
                }
            }
        };
        const Matrix6d identity = Matrix6d::Identity();
        Matrix6d smoothnessMetric = Matrix6d::Identity();
        smoothnessMetric.block<3, 3>(0, 0) *= std::max(
            1.0, static_cast<double>(
                mConfig.frame_pose_graph_rotation_smoothness_scale));
        for (size_t index = 0; index < frameCount; ++index) {
            const int node = static_cast<int>(index);
            if (linearizations[index].supported) {
                addBlock(node, node, linearizations[index].hessian, 1.0);
                gradient.segment<6>(6 * node) +=
                    linearizations[index].gradient;
            }
            if (identityWeight > 0.0) {
                addBlock(node, node, identity, identityWeight);
                gradient.segment<6>(6 * node) +=
                    identityWeight * states[index];
            }
        }

        const auto addPairEdge = [&]
            (int left, int right, const FramePairLinearization& edge,
             double weight) {
            if (!edge.supported || weight <= 0.0) return;
            addBlock(left, left,
                edge.hessian.block<6, 6>(0, 0), weight);
            addBlock(left, right,
                edge.hessian.block<6, 6>(0, 6), weight);
            addBlock(right, left,
                edge.hessian.block<6, 6>(6, 0), weight);
            addBlock(right, right,
                edge.hessian.block<6, 6>(6, 6), weight);
            gradient.segment<6>(6 * left) += weight *
                edge.gradient.segment<6>(0);
            gradient.segment<6>(6 * right) += weight *
                edge.gradient.segment<6>(6);
        };
        for (size_t edgeIndex = 0;
             edgeIndex < pairLinearizations.size(); ++edgeIndex) {
            addPairEdge(
                static_cast<int>(edgeIndex),
                static_cast<int>(edgeIndex + 1),
                pairLinearizations[edgeIndex], pairwiseWeight);
        }
        for (size_t edgeIndex = 0;
             edgeIndex < loopLinearizations.size(); ++edgeIndex) {
            addPairEdge(
                static_cast<int>(loopEdges[edgeIndex].left),
                static_cast<int>(loopEdges[edgeIndex].right),
                loopLinearizations[edgeIndex], loopWeight);
        }

        if (odometryWeight > 0.0) {
            for (size_t index = 1; index < frameCount; ++index) {
                const int left = static_cast<int>(index - 1);
                const int right = static_cast<int>(index);
                const Vector6d residual = states[index] - states[index - 1];
                addBlock(left, left, smoothnessMetric, odometryWeight);
                addBlock(right, right, smoothnessMetric, odometryWeight);
                addBlock(left, right, smoothnessMetric, -odometryWeight);
                addBlock(right, left, smoothnessMetric, -odometryWeight);
                gradient.segment<6>(6 * left) -=
                    odometryWeight * smoothnessMetric * residual;
                gradient.segment<6>(6 * right) +=
                    odometryWeight * smoothnessMetric * residual;
            }
        }

        if (accelerationWeight > 0.0) {
            const double coefficients[3] = {1.0, -2.0, 1.0};
            for (size_t index = 0; index + 2 < frameCount; ++index) {
                const int nodes[3] = {
                    static_cast<int>(index),
                    static_cast<int>(index + 1),
                    static_cast<int>(index + 2)};
                const Vector6d residual = states[index] -
                    2.0 * states[index + 1] + states[index + 2];
                for (int a = 0; a < 3; ++a) {
                    gradient.segment<6>(6 * nodes[a]) +=
                        accelerationWeight * coefficients[a] *
                        smoothnessMetric * residual;
                    for (int b = 0; b < 3; ++b) {
                        addBlock(nodes[a], nodes[b], smoothnessMetric,
                            accelerationWeight * coefficients[a] *
                            coefficients[b]);
                    }
                }
            }
        }

        const double damping = 1e-5;
        for (int node = 0; node < static_cast<int>(frameCount); ++node) {
            addBlock(node, node, identity, damping);
        }
        Eigen::SparseMatrix<double> hessian(dimensions, dimensions);
        hessian.setFromTriplets(triplets.begin(), triplets.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.compute(hessian);
        if (solver.info() != Eigen::Success) break;
        const Eigen::VectorXd step = solver.solve(-gradient);
        if (solver.info() != Eigen::Success || !step.allFinite()) break;

        float maximumAppliedDisplacement = 0.0f;
        float maximumAppliedRotation = 0.0f;
        for (size_t index = 0; index < frameCount; ++index) {
            Eigen::Vector3f rotation = step.segment<3>(
                static_cast<int>(6 * index)).cast<float>();
            Eigen::Vector3f displacement = step.segment<3>(
                static_cast<int>(6 * index + 3)).cast<float>();
            const float angle = rotation.norm();
            if (angle > maximumStepRotation && angle > 1e-8f) {
                rotation *= maximumStepRotation / angle;
            }
            const float distance = displacement.norm();
            if (distance > maximumStepDisplacement && distance > 1e-8f) {
                displacement *= maximumStepDisplacement / distance;
            }
            const Eigen::Vector3f correctedPivot = Apply(
                corrections[index], framePivots[index]);
            const Eigen::Matrix3f incrementalRotation =
                RotationFromVector(rotation);
            Eigen::Matrix4f increment = Eigen::Matrix4f::Identity();
            increment.block<3, 3>(0, 0) = incrementalRotation;
            increment.block<3, 1>(0, 3) = correctedPivot + displacement -
                incrementalRotation * correctedPivot;
            corrections[index] = CapCorrection(
                increment * corrections[index], framePivots[index],
                maximumTotalDisplacement, maximumTotalRotation);
            maximumAppliedDisplacement = std::max(
                maximumAppliedDisplacement, displacement.norm());
            maximumAppliedRotation = std::max(
                maximumAppliedRotation, rotation.norm());
        }
        localReport.iterations = iteration + 1;
        if (maximumAppliedDisplacement < 2e-4f &&
            maximumAppliedRotation < 0.005f * kPi / 180.0f) {
            break;
        }
    }

    std::vector<FrameLinearization> finalLinearizations(frameCount);
    std::vector<float> finalResiduals;
    std::vector<float> finalRelativeResiduals;
    std::vector<uint8_t> directlySupported(frameCount, 0);
    finalResiduals.reserve(frameCount);
    for (size_t index = 0; index < frameCount; ++index) {
        finalLinearizations[index] = linearizeFrame(
            framePoints[index], framePivots[index], corrections[index]);
        if (finalLinearizations[index].supported) {
            directlySupported[index] = 1;
            finalResiduals.push_back(
                finalLinearizations[index].median_residual_m);
            ++localReport.frames_anchored;
            localReport.anchor_matches += finalLinearizations[index].matches;
        }
    }
    if (usePairwiseGeometry) {
        LocalPosePointVector correctedPivots;
        const auto geometry = buildCorrectedFrameGeometry(
            framePoints, frameNormals, corrections, correctedPivots);
        localReport.pair_edges_supported = 0;
        localReport.pair_matches = 0;
        std::vector<float> pairResiduals;
        for (size_t index = 1; index < frameCount; ++index) {
            const FramePairLinearization edge = linearizeFramePair(
                index - 1, index, geometry, correctedPivots,
                adjacentOptions);
            if (!edge.supported) continue;
            ++localReport.pair_edges_supported;
            localReport.pair_matches += edge.matches;
            pairResiduals.push_back(edge.median_residual_m);
            finalRelativeResiduals.push_back(edge.median_residual_m);
            directlySupported[index - 1] = 1;
            directlySupported[index] = 1;
        }
        localReport.pair_supported_edge_ratio = static_cast<float>(
            localReport.pair_edges_supported) / static_cast<float>(
            std::max(1, localReport.pair_edges_total));
        if (!pairResiduals.empty()) {
            localReport.pair_median_after_m = Quantile(
                pairResiduals, 0.50f);
        }
    }
    if (!loopEdges.empty()) {
        LocalPosePointVector correctedPivots;
        const auto geometry = buildCorrectedFrameGeometry(
            loopFramePoints, loopFrameNormals, corrections,
            correctedPivots);
        localReport.loop_edges_supported = 0;
        localReport.loop_matches = 0;
        std::vector<float> loopResiduals;
        for (const FrameEdge& candidate : loopEdges) {
            const FramePairLinearization edge = linearizeFramePair(
                candidate.left, candidate.right, geometry,
                correctedPivots, loopOptions);
            if (!edge.supported) continue;
            ++localReport.loop_edges_supported;
            localReport.loop_matches += edge.matches;
            loopResiduals.push_back(edge.median_residual_m);
            finalRelativeResiduals.push_back(edge.median_residual_m);
            directlySupported[candidate.left] = 1;
            directlySupported[candidate.right] = 1;
        }
        localReport.loop_supported_edge_ratio = static_cast<float>(
            localReport.loop_edges_supported) / static_cast<float>(
            std::max(1, localReport.loop_edges_candidates));
        if (!loopResiduals.empty()) {
            localReport.loop_median_after_m = Quantile(
                loopResiduals, 0.50f);
        }
    }
    localReport.frames_relative_supported = static_cast<int>(std::count(
        directlySupported.begin(), directlySupported.end(),
        static_cast<uint8_t>(1))) - localReport.frames_anchored;
    localReport.frames_relative_supported = std::max(
        0, localReport.frames_relative_supported);
    const int supportedFrames = static_cast<int>(std::count(
        directlySupported.begin(), directlySupported.end(),
        static_cast<uint8_t>(1)));
    localReport.supported_frame_ratio = static_cast<float>(supportedFrames) /
        static_cast<float>(std::max<size_t>(1, frameCount));
    const std::vector<float>& finalObjectiveResiduals = hasUnaryTarget
        ? finalResiduals : finalRelativeResiduals;
    localReport.median_after_m = Quantile(
        finalObjectiveResiduals, 0.50f);
    const float improvement =
        localReport.median_before_m - localReport.median_after_m;
    if (std::isfinite(improvement) &&
        std::isfinite(localReport.median_before_m) &&
        localReport.median_before_m > 1e-6f) {
        localReport.residual_improvement_ratio =
            improvement / localReport.median_before_m;
    }

    std::vector<int> graphSupport(frameCount, 0);
    const int maximumGap = std::max(
        0, mConfig.trajectory_max_interpolation_gap_frames);
    std::vector<int> distanceToSupport(
        frameCount, std::numeric_limits<int>::max());
    int last = std::numeric_limits<int>::min() / 2;
    for (size_t index = 0; index < frameCount; ++index) {
        if (directlySupported[index] || fallbackSupport[index] > 0) {
            last = static_cast<int>(index);
        }
        distanceToSupport[index] = static_cast<int>(index) - last;
    }
    last = std::numeric_limits<int>::max() / 2;
    for (size_t ordinal = frameCount; ordinal-- > 0;) {
        if (directlySupported[ordinal] || fallbackSupport[ordinal] > 0) {
            last = static_cast<int>(ordinal);
        }
        distanceToSupport[ordinal] = std::min(
            distanceToSupport[ordinal], last - static_cast<int>(ordinal));
    }
    for (size_t index = 0; index < frameCount; ++index) {
        if (directlySupported[index] || fallbackSupport[index] > 0 ||
            distanceToSupport[index] <= maximumGap) {
            graphSupport[index] = std::max(1, fallbackSupport[index]);
        }
    }

    std::vector<float> displacements;
    std::vector<float> rotations;
    std::vector<float> transitionDisplacements;
    std::vector<float> transitionRotations;
    for (size_t index = 0; index < frameCount; ++index) {
        if (graphSupport[index] <= 0) continue;
        const float displacement = (
            Apply(corrections[index], framePivots[index]) -
            framePivots[index]).norm();
        const float rotation = RotationDegrees(corrections[index]);
        displacements.push_back(displacement);
        rotations.push_back(rotation);
        if (displacement > 0.001f || rotation > 0.01f) {
            ++localReport.frames_corrected;
        }
        if (index == 0 || graphSupport[index - 1] <= 0) continue;
        const Eigen::Vector3f pivot = 0.5f * (
            framePivots[index - 1] + framePivots[index]);
        transitionDisplacements.push_back(
            CorrectionTransitionDisplacement(
                corrections[index - 1], corrections[index], pivot));
        transitionRotations.push_back(
            CorrectionTransitionRotation(
                corrections[index - 1], corrections[index]));
    }
    localReport.correction_p90_m = Quantile(displacements, 0.90f);
    localReport.rotation_p90_deg = Quantile(rotations, 0.90f);
    localReport.transition_p90_m = Quantile(
        transitionDisplacements, 0.90f);
    localReport.transition_p90_deg = Quantile(
        transitionRotations, 0.90f);

    const float minimumRatio = std::max(
        0.0f, mConfig.frame_pose_graph_min_improvement_ratio);
    float requiredImprovement = std::max(
        0.0f, mConfig.frame_pose_graph_min_improvement_m);
    if (minimumRatio > 0.0f &&
        std::isfinite(localReport.median_before_m) &&
        localReport.median_before_m > 0.0f) {
        requiredImprovement = std::min(
            requiredImprovement,
            minimumRatio * localReport.median_before_m);
    }
    localReport.accepted =
        supportedFrames > 0 &&
        localReport.supported_frame_ratio >= std::max(
            0.0f, mConfig.frame_pose_graph_min_supported_frame_ratio) &&
        std::isfinite(improvement) &&
        improvement >= requiredImprovement &&
        localReport.residual_improvement_ratio >= minimumRatio &&
        localReport.correction_p90_m <= std::max(
            0.01f, displacementEnvelope) &&
        localReport.rotation_p90_deg <= std::max(
            0.1f, rotationEnvelopeDegrees) &&
        localReport.transition_p90_m <= std::max(
            0.002f, mConfig.frame_pose_graph_max_transition_p90_m) &&
        localReport.transition_p90_deg <= std::max(
            0.02f, mConfig.frame_pose_graph_max_transition_p90_deg);

    if (report) *report = localReport;
    if (!localReport.accepted) return fallback;
    if (supportFrames) *supportFrames = graphSupport;
    return corrections;
}

LocalPoseMatrixVector RgbdBootstrapPoseRefiner::Refine(
    const std::vector<LocalPosePointVector>& framePoints,
    const LocalPosePointVector& framePivots,
    const RgbdLocalPoseRefinementConfig& config,
    std::vector<int>* supportWindows,
    RgbdBootstrapPoseReport* report) {
    RgbdBootstrapPoseReport localReport;
    const size_t frameCount = std::min(
        framePoints.size(), framePivots.size());
    LocalPoseMatrixVector identity(
        frameCount, Eigen::Matrix4f::Identity());
    if (supportWindows) supportWindows->assign(frameCount, 0);
    if (!config.enabled || !config.bootstrap_enabled || frameCount == 0) {
        if (report) *report = localReport;
        return identity;
    }

    const int blockSize = std::max(2, config.bootstrap_block_keyframes);
    BootstrapBlockVector blocks;
    for (int begin = 0; begin < static_cast<int>(frameCount);
         begin += blockSize) {
        BootstrapBlock block;
        block.begin = begin;
        block.end = std::min(
            static_cast<int>(frameCount), begin + blockSize);
        block.center = (block.begin + block.end - 1) / 2;
        LocalPosePointVector combined;
        size_t reserve = 0;
        for (int index = block.begin; index < block.end; ++index) {
            reserve += framePoints[static_cast<size_t>(index)].size();
            block.pivot += framePivots[static_cast<size_t>(index)];
        }
        block.pivot /= static_cast<float>(
            std::max(1, block.end - block.begin));
        combined.reserve(reserve);
        for (int index = block.begin; index < block.end; ++index) {
            const auto& points = framePoints[static_cast<size_t>(index)];
            combined.insert(combined.end(), points.begin(), points.end());
        }
        block.points = DownsampleDeterministic(
            combined, config.bootstrap_voxel_m,
            std::max(config.minimum_matches,
                     config.bootstrap_max_points_per_block));
        blocks.push_back(std::move(block));
    }
    localReport.blocks_total = static_cast<int>(blocks.size());
    if (blocks.size() < 2) {
        if (report) *report = localReport;
        return identity;
    }

    const BootstrapPass forward = RunBootstrapPass(
        blocks, config, true);
    const BootstrapPass backward = RunBootstrapPass(
        blocks, config, false);
    const std::vector<BootstrapEdgeConsensus> edgeConsensus =
        BuildBootstrapEdgeConsensus(blocks, forward, backward, config);
    localReport.forward_blocks_accepted = forward.accepted;
    localReport.backward_blocks_accepted = backward.accepted;
    for (size_t index = 1; index < edgeConsensus.size(); ++index) {
        if (edgeConsensus[index].accepted) {
            ++localReport.bidirectional_edges_accepted;
        } else {
            ++localReport.bidirectional_edges_rejected;
        }
    }

    RgbdLocalPoseWindowVector windows;
    windows.reserve(blocks.size());
    const float denominator = static_cast<float>(blocks.size() - 1);
    for (size_t index = 0; index < blocks.size(); ++index) {
        const bool endpoint = index == 0 || index + 1 == blocks.size();
        const bool leftConsensus =
            index > 0 && edgeConsensus[index].accepted;
        const bool rightConsensus =
            index + 1 < blocks.size() &&
            edgeConsensus[index + 1].accepted;
        // Interior blocks need independent agreement on both temporal
        // sides. A single aliased shelf match must not bend all following
        // keyframes through Gaussian correction blending.
        const bool blockConsensus = endpoint ||
            (leftConsensus && rightConsensus);
        if (!blockConsensus) continue;

        const float backwardWeight =
            static_cast<float>(index) / denominator;
        const float forwardWeight = 1.0f - backwardWeight;
        const float forwardReliability = forward.constrained[index]
            ? 1.0f : 0.0f;
        const float backwardReliability = backward.constrained[index]
            ? 1.0f : 0.0f;

        RgbdLocalPoseWindow window;
        window.begin = blocks[index].begin;
        window.end = blocks[index].end;
        window.center = blocks[index].center;
        window.pivot = blocks[index].pivot;
        window.correction = AverageCorrectionsAtPivot(
            window.pivot,
            forward.corrections[index],
            forwardWeight * forwardReliability,
            backward.corrections[index],
            backwardWeight * backwardReliability,
            config.bootstrap_identity_regularization, config);
        window.report.accepted = true;
        window.report.source_points = static_cast<int>(
            blocks[index].points.size());
        windows.push_back(std::move(window));
        ++localReport.consensus_blocks;
    }

    RgbdLocalPoseRefinementConfig blendConfig = config;
    blendConfig.window_step = blockSize;
    RgbdLocalPoseRefiner blender(blocks.front().points, blendConfig);
    LocalPoseMatrixVector corrections = blender.BlendCorrections(
        framePivots, windows, supportWindows);

    std::vector<float> beforeResiduals;
    std::vector<float> afterResiduals;
    for (const auto& item : forward.accepted_reports) {
        beforeResiduals.push_back(item.median_before_m);
        afterResiduals.push_back(item.median_after_m);
    }
    for (const auto& item : backward.accepted_reports) {
        beforeResiduals.push_back(item.median_before_m);
        afterResiduals.push_back(item.median_after_m);
    }
    std::vector<float> displacements;
    std::vector<float> rotations;
    displacements.reserve(corrections.size());
    rotations.reserve(corrections.size());
    for (size_t index = 0; index < corrections.size(); ++index) {
        const float displacement = (
            Apply(corrections[index], framePivots[index]) -
            framePivots[index]).norm();
        const float rotation = RotationDegrees(corrections[index]);
        displacements.push_back(displacement);
        rotations.push_back(rotation);
        if (displacement > 0.001f || rotation > 0.01f) {
            ++localReport.frames_corrected;
        }
    }
    localReport.median_before_m = Quantile(beforeResiduals, 0.50f);
    localReport.median_after_m = Quantile(afterResiduals, 0.50f);
    localReport.correction_p90_m = Quantile(displacements, 0.90f);
    localReport.rotation_p90_deg = Quantile(rotations, 0.90f);
    const float improvement =
        localReport.median_before_m - localReport.median_after_m;
    if (std::isfinite(improvement) &&
        std::isfinite(localReport.median_before_m) &&
        localReport.median_before_m > 1e-6f) {
        localReport.residual_improvement_ratio =
            improvement / localReport.median_before_m;
    }
    localReport.consensus_edge_ratio = static_cast<float>(
        localReport.bidirectional_edges_accepted) /
        static_cast<float>(std::max(1, localReport.blocks_total - 1));
    localReport.route_accepted =
        std::isfinite(improvement) &&
        improvement >= std::max(
            0.0f, config.bootstrap_min_route_improvement_m) &&
        localReport.residual_improvement_ratio >= std::max(
            0.0f, config.bootstrap_min_route_improvement_ratio) &&
        localReport.consensus_edge_ratio >= std::max(
            0.0f, config.bootstrap_min_consensus_edge_ratio) &&
        localReport.correction_p90_m <= std::max(
            0.01f, config.bootstrap_max_route_displacement_p90_m) &&
        localReport.rotation_p90_deg <= std::max(
            0.1f, config.bootstrap_max_route_rotation_p90_deg);
    if (!localReport.route_accepted) {
        localReport.frames_corrected = 0;
        if (supportWindows) supportWindows->assign(frameCount, 0);
        if (report) *report = localReport;
        return identity;
    }
    if (report) *report = localReport;
    return corrections;
}

} // namespace ORB_SLAM3
