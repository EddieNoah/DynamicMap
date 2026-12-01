#include "RgbdPriorRouteFusion.h"

#include "KeyFrame.h"
#include "MapUpdater.h"

#include <boost/filesystem.hpp>

#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <utility>

namespace ORB_SLAM3 {
namespace {

namespace fs = boost::filesystem;

constexpr char kArchiveMagic[8] = {'D', 'M', 'R', 'O', 'U', 'T', 'E', '1'};
constexpr uint32_t kArchiveVersion = 1;
constexpr uint32_t kMaximumRoutes = 64;
constexpr uint32_t kMaximumFramesPerRoute = 100000;
constexpr uint32_t kMaximumPointsPerFrame = 1000000;

Eigen::Vector3f Apply(const Eigen::Matrix4f& transform,
                      const Eigen::Vector3f& point) {
    return (transform * Eigen::Vector4f(
        point.x(), point.y(), point.z(), 1.0f)).head<3>();
}

float RotationDegrees(const Eigen::Matrix4f& transform) {
    Eigen::Quaternionf rotation(transform.block<3, 3>(0, 0));
    if (!rotation.coeffs().allFinite() || rotation.norm() <= 1e-6f) {
        return std::numeric_limits<float>::infinity();
    }
    rotation.normalize();
    const float cosine = std::max(-1.0f, std::min(1.0f,
        std::abs(rotation.w())));
    return 2.0f * std::acos(cosine) * 57.2957795131f;
}

struct VoxelAccumulator {
    Eigen::Vector3f sum = Eigen::Vector3f::Zero();
    float weight = 0.0f;
};

LocalPosePointVector Downsample(
    const LocalPosePointVector& points,
    float voxelSize,
    int maximumPoints) {
    std::unordered_map<VoxelKey, VoxelAccumulator, VoxelKeyHash> buckets;
    buckets.reserve(points.size());
    for (const Eigen::Vector3f& point : points) {
        if (!point.allFinite()) continue;
        auto& bucket = buckets[MapUpdater::PointToVoxel(point, voxelSize)];
        bucket.sum += point;
        bucket.weight += 1.0f;
    }

    std::vector<std::pair<VoxelKey, Eigen::Vector3f>> ordered;
    ordered.reserve(buckets.size());
    for (const auto& item : buckets) {
        if (item.second.weight <= 0.0f) continue;
        ordered.emplace_back(
            item.first, item.second.sum / item.second.weight);
    }
    std::sort(ordered.begin(), ordered.end(),
        [](const std::pair<VoxelKey, Eigen::Vector3f>& left,
           const std::pair<VoxelKey, Eigen::Vector3f>& right) {
            if (left.first.x != right.first.x) {
                return left.first.x < right.first.x;
            }
            if (left.first.y != right.first.y) {
                return left.first.y < right.first.y;
            }
            return left.first.z < right.first.z;
        });

    LocalPosePointVector output;
    const size_t wanted = maximumPoints > 0
        ? std::min(ordered.size(), static_cast<size_t>(maximumPoints))
        : ordered.size();
    output.reserve(wanted);
    if (wanted == ordered.size()) {
        for (const auto& item : ordered) output.push_back(item.second);
        return output;
    }
    const double stride = static_cast<double>(ordered.size()) /
                          static_cast<double>(wanted);
    for (size_t index = 0; index < wanted; ++index) {
        const size_t selected = std::min(
            ordered.size() - 1,
            static_cast<size_t>(std::floor(index * stride)));
        output.push_back(ordered[selected].second);
    }
    return output;
}

float QuantileValue(std::vector<float> values, float quantile) {
    if (values.empty()) return 0.0f;
    values.erase(std::remove_if(values.begin(), values.end(),
        [](float value) { return !std::isfinite(value); }), values.end());
    if (values.empty()) return 0.0f;
    std::sort(values.begin(), values.end());
    const float clamped = std::max(0.0f, std::min(1.0f, quantile));
    const float position = clamped * static_cast<float>(values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = std::min(values.size() - 1, lower + 1);
    const float fraction = position - static_cast<float>(lower);
    return (1.0f - fraction) * values[lower] + fraction * values[upper];
}

float WrapQuarterTurn(float angle) {
    return 0.25f * std::atan2(std::sin(4.0f * angle),
                             std::cos(4.0f * angle));
}

float WrapHalfTurn(float angle) {
    return 0.5f * std::atan2(std::sin(2.0f * angle),
                            std::cos(2.0f * angle));
}

float RobustLocation(const std::vector<float>& values) {
    if (values.empty()) return 0.0f;
    const float median = QuantileValue(values, 0.5f);
    std::vector<float> deviations;
    deviations.reserve(values.size());
    for (float value : values) deviations.push_back(std::abs(value - median));
    const float scale = std::max(
        0.03f, 1.4826f * QuantileValue(std::move(deviations), 0.5f));
    const float huber = 1.5f * scale;
    float weightedSum = 0.0f;
    float weightSum = 0.0f;
    for (float value : values) {
        if (!std::isfinite(value)) continue;
        const float residual = std::abs(value - median);
        const float weight = residual <= huber || residual <= 1e-6f
            ? 1.0f : huber / residual;
        weightedSum += weight * value;
        weightSum += weight;
    }
    return weightSum > 1e-6f ? weightedSum / weightSum : median;
}

struct RobustLineFit {
    bool valid = false;
    float center = 0.0f;
    float intercept = 0.0f;
    float slope = 0.0f;
};

RobustLineFit FitRobustLine(const std::vector<float>& along,
                            const std::vector<float>& lateral,
                            const std::vector<float>& baseWeights = {}) {
    RobustLineFit fit;
    if (along.size() != lateral.size() || along.size() < 3u ||
        (!baseWeights.empty() && baseWeights.size() != along.size())) {
        return fit;
    }

    std::vector<float> finiteAlong;
    std::vector<float> finiteLateral;
    std::vector<float> finiteWeights;
    finiteAlong.reserve(along.size());
    finiteLateral.reserve(lateral.size());
    finiteWeights.reserve(lateral.size());
    for (size_t index = 0; index < along.size(); ++index) {
        const float weight = baseWeights.empty() ? 1.0f : baseWeights[index];
        if (!std::isfinite(along[index]) ||
            !std::isfinite(lateral[index]) ||
            !std::isfinite(weight) || weight <= 0.0f) {
            continue;
        }
        finiteAlong.push_back(along[index]);
        finiteLateral.push_back(lateral[index]);
        finiteWeights.push_back(weight);
    }
    if (finiteAlong.size() < 3u) return fit;

    fit.center = QuantileValue(finiteAlong, 0.50f);
    std::vector<size_t> sampled;
    const size_t maximumSamples = 192u;
    const size_t wanted = std::min(maximumSamples, finiteAlong.size());
    sampled.reserve(wanted);
    if (wanted == finiteAlong.size()) {
        for (size_t index = 0; index < wanted; ++index) {
            sampled.push_back(index);
        }
    } else {
        const double stride = static_cast<double>(finiteAlong.size()) /
                              static_cast<double>(wanted);
        for (size_t index = 0; index < wanted; ++index) {
            sampled.push_back(std::min(
                finiteAlong.size() - 1u,
                static_cast<size_t>(std::floor(index * stride))));
        }
    }

    std::vector<float> slopes;
    slopes.reserve(sampled.size() * (sampled.size() - 1u) / 2u);
    for (size_t left = 0; left < sampled.size(); ++left) {
        for (size_t right = left + 1u; right < sampled.size(); ++right) {
            const size_t first = sampled[left];
            const size_t second = sampled[right];
            const float delta = finiteAlong[second] - finiteAlong[first];
            if (std::abs(delta) < 0.50f) continue;
            const float slope =
                (finiteLateral[second] - finiteLateral[first]) / delta;
            if (std::isfinite(slope)) slopes.push_back(slope);
        }
    }
    if (slopes.empty()) return fit;
    fit.slope = QuantileValue(std::move(slopes), 0.50f);

    std::vector<float> intercepts;
    intercepts.reserve(finiteAlong.size());
    for (size_t index = 0; index < finiteAlong.size(); ++index) {
        intercepts.push_back(finiteLateral[index] - fit.slope *
            (finiteAlong[index] - fit.center));
    }
    fit.intercept = RobustLocation(intercepts);

    // Two Huber-weighted least-squares refinements retain the Theil-Sen
    // initialization's outlier resistance while improving metric accuracy.
    for (int iteration = 0; iteration < 2; ++iteration) {
        std::vector<float> residuals;
        residuals.reserve(finiteAlong.size());
        for (size_t index = 0; index < finiteAlong.size(); ++index) {
            const float predicted = fit.intercept + fit.slope *
                (finiteAlong[index] - fit.center);
            residuals.push_back(std::abs(finiteLateral[index] - predicted));
        }
        const float huber = std::max(
            0.03f, 2.5f * 1.4826f * QuantileValue(residuals, 0.50f));
        float sumW = 0.0f;
        float sumX = 0.0f;
        float sumY = 0.0f;
        float sumXX = 0.0f;
        float sumXY = 0.0f;
        for (size_t index = 0; index < finiteAlong.size(); ++index) {
            const float x = finiteAlong[index] - fit.center;
            const float predicted = fit.intercept + fit.slope * x;
            const float residual = std::abs(
                finiteLateral[index] - predicted);
            const float robustWeight = residual <= huber ||
                    residual <= 1e-6f
                ? 1.0f : huber / residual;
            const float weight = finiteWeights[index] * robustWeight;
            sumW += weight;
            sumX += weight * x;
            sumY += weight * finiteLateral[index];
            sumXX += weight * x * x;
            sumXY += weight * x * finiteLateral[index];
        }
        const float determinant = sumW * sumXX - sumX * sumX;
        if (sumW <= 1e-6f || std::abs(determinant) <= 1e-8f) break;
        fit.intercept = (sumY * sumXX - sumX * sumXY) / determinant;
        fit.slope = (sumW * sumXY - sumX * sumY) / determinant;
    }
    fit.valid = std::isfinite(fit.center) &&
                std::isfinite(fit.intercept) && std::isfinite(fit.slope);
    return fit;
}

struct ManhattanFrameEvidence {
    bool valid = false;
    float axis_rad = 0.0f;
    float strength = 0.0f;
    int vertical_normals = 0;
};

ManhattanFrameEvidence EstimateManhattanFrameEvidence(
    const RgbdPriorFrame& frame,
    const RgbdManhattanYawConfig& config) {
    ManhattanFrameEvidence evidence;
    LocalPosePointVector points = Downsample(
        LocalPosePointVector(frame.points.begin(), frame.points.end()),
        std::max(0.02f, config.normal_voxel_m),
        std::max(config.normal_neighbors + 1,
                 config.maximum_points_per_frame));
    const int neighbors = std::max(6, config.normal_neighbors);
    if (points.size() < static_cast<size_t>(neighbors + 1)) return evidence;

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(
        new pcl::PointCloud<pcl::PointXYZ>());
    cloud->reserve(points.size());
    for (const Eigen::Vector3f& point : points) {
        if (point.allFinite()) {
            cloud->emplace_back(point.x(), point.y(), point.z());
        }
    }
    if (cloud->size() < static_cast<size_t>(neighbors + 1)) return evidence;

    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(cloud);
    std::vector<int> indices(static_cast<size_t>(neighbors));
    std::vector<float> squaredDistances(static_cast<size_t>(neighbors));
    float cosineSum = 0.0f;
    float sineSum = 0.0f;
    float weightSum = 0.0f;
    const float maximumCurvature = std::max(
        1e-4f, config.maximum_normal_curvature);
    const float maximumVerticalZ = std::max(
        0.05f, std::min(0.95f, config.maximum_vertical_normal_z));

    for (const pcl::PointXYZ& query : cloud->points) {
        if (tree.nearestKSearch(
                query, neighbors, indices, squaredDistances) < neighbors) {
            continue;
        }
        Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
        for (int index : indices) {
            const pcl::PointXYZ& point = cloud->points[
                static_cast<size_t>(index)];
            centroid += Eigen::Vector3f(point.x, point.y, point.z);
        }
        centroid /= static_cast<float>(neighbors);
        Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
        for (int index : indices) {
            const pcl::PointXYZ& point = cloud->points[
                static_cast<size_t>(index)];
            const Eigen::Vector3f centered =
                Eigen::Vector3f(point.x, point.y, point.z) - centroid;
            covariance.noalias() += centered * centered.transpose();
        }
        covariance /= static_cast<float>(neighbors);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
        if (solver.info() != Eigen::Success) continue;
        const Eigen::Vector3f eigenvalues = solver.eigenvalues();
        const float total = eigenvalues.sum();
        if (!eigenvalues.allFinite() || total <= 1e-8f ||
            eigenvalues.y() <= 1e-6f) {
            continue;
        }
        Eigen::Vector3f normal = solver.eigenvectors().col(0);
        if (!normal.allFinite() || normal.norm() <= 1e-6f) continue;
        normal.normalize();
        const float curvature = eigenvalues.x() / total;
        if (curvature > maximumCurvature ||
            std::abs(normal.z()) > maximumVerticalZ) {
            continue;
        }
        const float curvatureWeight = std::max(
            0.0f, 1.0f - curvature / maximumCurvature);
        const float verticalWeight = std::max(
            0.0f, 1.0f - std::abs(normal.z()) / maximumVerticalZ);
        const float weight = curvatureWeight * verticalWeight;
        if (weight <= 1e-4f) continue;
        const float angle = std::atan2(normal.y(), normal.x());
        cosineSum += weight * std::cos(4.0f * angle);
        sineSum += weight * std::sin(4.0f * angle);
        weightSum += weight;
        ++evidence.vertical_normals;
    }

    if (evidence.vertical_normals < std::max(
            10, config.minimum_normals_per_frame) || weightSum <= 1e-6f) {
        return evidence;
    }
    evidence.strength = std::sqrt(
        cosineSum * cosineSum + sineSum * sineSum) / weightSum;
    if (!std::isfinite(evidence.strength) ||
        evidence.strength < std::max(0.0f,
            config.minimum_frame_strength)) {
        return evidence;
    }
    evidence.axis_rad = 0.25f * std::atan2(sineSum, cosineSum);
    evidence.valid = std::isfinite(evidence.axis_rad);
    return evidence;
}

struct LateralSurfaceObservation {
    std::array<bool, 2> valid{{false, false}};
    std::array<float, 2> coordinate{{0.0f, 0.0f}};
    std::array<int, 2> support{{0, 0}};
};

struct SurfaceBin {
    float coordinate_sum = 0.0f;
    float weight = 0.0f;
    int points = 0;
};

LateralSurfaceObservation EstimateLateralSurfaceObservation(
    const RgbdPriorFrame& frame,
    const Eigen::Vector2f& lateral,
    const RgbdManhattanYawConfig& config,
    float maximumDistanceM,
    float binSizeM,
    float maximumAngleResidualRad) {
    LateralSurfaceObservation observation;
    if (!frame.camera_position.allFinite() || !lateral.allFinite() ||
        lateral.norm() <= 1e-6f) {
        return observation;
    }

    LocalPosePointVector points = Downsample(
        LocalPosePointVector(frame.points.begin(), frame.points.end()),
        std::max(0.02f, config.normal_voxel_m),
        std::max(config.normal_neighbors + 1,
                 config.maximum_points_per_frame));
    const int neighbors = std::max(6, config.normal_neighbors);
    if (points.size() < static_cast<size_t>(neighbors + 1)) {
        return observation;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(
        new pcl::PointCloud<pcl::PointXYZ>());
    cloud->reserve(points.size());
    for (const Eigen::Vector3f& point : points) {
        if (point.allFinite()) {
            cloud->emplace_back(point.x(), point.y(), point.z());
        }
    }
    if (cloud->size() < static_cast<size_t>(neighbors + 1)) {
        return observation;
    }

    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(cloud);
    std::vector<int> indices(static_cast<size_t>(neighbors));
    std::vector<float> squaredDistances(static_cast<size_t>(neighbors));
    std::array<std::unordered_map<int, SurfaceBin>, 2> bins;
    const Eigen::Vector2f unitLateral = lateral.normalized();
    const float cameraCoordinate = unitLateral.dot(
        frame.camera_position.head<2>());
    const float maximumCurvature = std::max(
        1e-4f, config.maximum_normal_curvature);
    const float maximumVerticalZ = std::max(
        0.05f, std::min(0.95f, config.maximum_vertical_normal_z));
    const float minimumAlignment = std::cos(std::max(
        1.0f / 57.2957795131f,
        std::min(44.0f / 57.2957795131f,
                 maximumAngleResidualRad)));
    const float minimumDistance = std::max(
        0.25f, 2.0f * std::max(0.02f, config.normal_voxel_m));
    const float maximumDistance = std::max(
        minimumDistance + 0.1f, maximumDistanceM);
    const float binSize = std::max(0.04f, binSizeM);

    for (const pcl::PointXYZ& query : cloud->points) {
        if (tree.nearestKSearch(
                query, neighbors, indices, squaredDistances) < neighbors) {
            continue;
        }
        Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
        for (int index : indices) {
            const pcl::PointXYZ& point = cloud->points[
                static_cast<size_t>(index)];
            centroid += Eigen::Vector3f(point.x, point.y, point.z);
        }
        centroid /= static_cast<float>(neighbors);
        Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
        for (int index : indices) {
            const pcl::PointXYZ& point = cloud->points[
                static_cast<size_t>(index)];
            const Eigen::Vector3f centered =
                Eigen::Vector3f(point.x, point.y, point.z) - centroid;
            covariance.noalias() += centered * centered.transpose();
        }
        covariance /= static_cast<float>(neighbors);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
        if (solver.info() != Eigen::Success) continue;
        const Eigen::Vector3f eigenvalues = solver.eigenvalues();
        const float total = eigenvalues.sum();
        if (!eigenvalues.allFinite() || total <= 1e-8f ||
            eigenvalues.y() <= 1e-6f) {
            continue;
        }
        Eigen::Vector3f normal = solver.eigenvectors().col(0);
        if (!normal.allFinite() || normal.norm() <= 1e-6f) continue;
        normal.normalize();
        const float curvature = eigenvalues.x() / total;
        if (curvature > maximumCurvature ||
            std::abs(normal.z()) > maximumVerticalZ) {
            continue;
        }
        const Eigen::Vector2f horizontalNormal = normal.head<2>();
        if (horizontalNormal.norm() <= 1e-6f) continue;
        const float alignment = std::abs(
            horizontalNormal.normalized().dot(unitLateral));
        if (alignment < minimumAlignment) continue;

        const Eigen::Vector2f xy(query.x, query.y);
        const float coordinate = unitLateral.dot(xy);
        const float relative = coordinate - cameraCoordinate;
        const float distance = std::abs(relative);
        if (!std::isfinite(coordinate) || distance < minimumDistance ||
            distance > maximumDistance) {
            continue;
        }
        const float curvatureWeight = std::max(
            0.0f, 1.0f - curvature / maximumCurvature);
        const float verticalWeight = std::max(
            0.0f, 1.0f - std::abs(normal.z()) / maximumVerticalZ);
        const float weight = curvatureWeight * verticalWeight *
                             alignment * alignment;
        if (weight <= 1e-4f) continue;
        const int side = relative < 0.0f ? 0 : 1;
        const int key = static_cast<int>(std::lround(coordinate / binSize));
        SurfaceBin& bin = bins[side][key];
        bin.coordinate_sum += weight * coordinate;
        bin.weight += weight;
        ++bin.points;
    }

    const int minimumPoints = std::max(
        6, config.minimum_normals_per_frame / 5);
    for (int side = 0; side < 2; ++side) {
        int bestKey = 0;
        float bestWeight = 0.0f;
        int bestPoints = 0;
        for (const auto& item : bins[side]) {
            float weight = 0.0f;
            int count = 0;
            for (int offset = -1; offset <= 1; ++offset) {
                const auto neighbor = bins[side].find(item.first + offset);
                if (neighbor == bins[side].end()) continue;
                weight += neighbor->second.weight;
                count += neighbor->second.points;
            }
            if (count >= minimumPoints && weight > bestWeight) {
                bestKey = item.first;
                bestWeight = weight;
                bestPoints = count;
            }
        }
        if (bestWeight <= 1e-6f || bestPoints < minimumPoints) continue;
        float coordinateSum = 0.0f;
        float weightSum = 0.0f;
        int pointCount = 0;
        for (int offset = -1; offset <= 1; ++offset) {
            const auto neighbor = bins[side].find(bestKey + offset);
            if (neighbor == bins[side].end()) continue;
            coordinateSum += neighbor->second.coordinate_sum;
            weightSum += neighbor->second.weight;
            pointCount += neighbor->second.points;
        }
        if (weightSum <= 1e-6f) continue;
        observation.valid[side] = true;
        observation.coordinate[side] = coordinateSum / weightSum;
        observation.support[side] = pointCount;
    }
    return observation;
}

LocalPosePointVector OptimizationPoints(
    const RgbdPriorFrame& frame,
    const RgbdPriorFusionConfig& config) {
    LocalPosePointVector points(frame.points.begin(), frame.points.end());
    return Downsample(points, config.optimization_voxel_m,
                      config.max_points_per_frame);
}

LocalPosePointVector BuildTarget(
    const RgbdPriorRouteVector& routes,
    size_t excludedRoute,
    const RgbdPriorFusionConfig& config) {
    LocalPosePointVector points;
    size_t reserve = 0;
    for (size_t routeIndex = 0; routeIndex < routes.size(); ++routeIndex) {
        if (routeIndex == excludedRoute) continue;
        for (const RgbdPriorFrame& frame : routes[routeIndex].frames) {
            reserve += std::min(
                frame.points.size(),
                static_cast<size_t>(config.max_points_per_frame));
        }
    }
    points.reserve(std::min(
        reserve, static_cast<size_t>(config.max_target_points) * 4u));
    for (size_t routeIndex = 0; routeIndex < routes.size(); ++routeIndex) {
        if (routeIndex == excludedRoute) continue;
        for (const RgbdPriorFrame& frame : routes[routeIndex].frames) {
            const LocalPosePointVector sampled = OptimizationPoints(frame, config);
            points.insert(points.end(), sampled.begin(), sampled.end());
        }
    }
    return Downsample(points, config.optimization_voxel_m,
                      config.max_target_points);
}

struct RouteUpdate {
    LocalPoseMatrixVector corrections;
    std::vector<int> support;
    RgbdLocalPoseRouteReport report;
};

RouteUpdate EstimateRouteUpdate(
    const RgbdPriorRoute& route,
    const LocalPosePointVector& target,
    const RgbdLocalPoseRefinementConfig& localConfig,
    const RgbdPriorFusionConfig& fusionConfig) {
    RouteUpdate update;
    if (route.frames.size() < 4 || target.empty()) return update;

    RgbdLocalPoseRefiner refiner(target, localConfig);
    if (!refiner.IsReady()) return update;

    std::vector<LocalPosePointVector> framePoints(route.frames.size());
    LocalPosePointVector pivots;
    pivots.reserve(route.frames.size());
    for (size_t index = 0; index < route.frames.size(); ++index) {
        framePoints[index] = OptimizationPoints(
            route.frames[index], fusionConfig);
        pivots.push_back(route.frames[index].camera_position);
    }

    const int window = std::max(4, localConfig.window_keyframes);
    const int step = std::max(2, localConfig.window_step);
    const int half = window / 2;
    std::vector<int> centers;
    for (int center = 0; center < static_cast<int>(route.frames.size());
         center += step) {
        centers.push_back(center);
    }
    if (centers.empty() ||
        centers.back() != static_cast<int>(route.frames.size()) - 1) {
        centers.push_back(static_cast<int>(route.frames.size()) - 1);
    }

    RgbdLocalPoseWindowVector windows;
    windows.reserve(centers.size());
    for (int center : centers) {
        const int begin = std::max(0, center - half);
        const int end = std::min(
            static_cast<int>(route.frames.size()), center + half + 1);
        LocalPosePointVector combined;
        size_t count = 0;
        for (int index = begin; index < end; ++index) {
            count += framePoints[static_cast<size_t>(index)].size();
        }
        combined.reserve(count);
        for (int index = begin; index < end; ++index) {
            const LocalPosePointVector& points =
                framePoints[static_cast<size_t>(index)];
            combined.insert(combined.end(), points.begin(), points.end());
        }
        combined = Downsample(
            combined, fusionConfig.optimization_voxel_m,
            fusionConfig.max_points_per_window);
        windows.push_back(refiner.RefineWindow(
            combined, center, begin, end));
    }

    const LocalPoseMatrixVector proposed = refiner.BlendCorrections(
        pivots, windows, &update.support);
    update.corrections = refiner.GuardRouteCorrections(
        pivots, windows, proposed, &update.support, &update.report);
    return update;
}

Eigen::Matrix4f DampedCorrection(
    const Eigen::Matrix4f& correction,
    const Eigen::Vector3f& pivot,
    float fraction) {
    if (!correction.allFinite() || fraction <= 0.0f) {
        return Eigen::Matrix4f::Identity();
    }
    const float clamped = std::max(0.0f, std::min(1.0f, fraction));
    Eigen::Quaternionf full(correction.block<3, 3>(0, 0));
    if (!full.coeffs().allFinite() || full.norm() <= 1e-6f) {
        return Eigen::Matrix4f::Identity();
    }
    full.normalize();
    const Eigen::Quaternionf rotation =
        Eigen::Quaternionf::Identity().slerp(clamped, full).normalized();
    const Eigen::Vector3f movedPivot = Apply(correction, pivot);
    const Eigen::Vector3f dampedPivot =
        pivot + clamped * (movedPivot - pivot);

    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    result.block<3, 3>(0, 0) = rotation.toRotationMatrix();
    result.block<3, 1>(0, 3) =
        dampedPivot - result.block<3, 3>(0, 0) * pivot;
    return result;
}

template <typename T>
bool WriteScalar(std::ofstream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

template <typename T>
bool ReadScalar(std::ifstream& stream, T& value) {
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

bool WriteString(std::ofstream& stream, const std::string& value) {
    if (value.size() > std::numeric_limits<uint32_t>::max()) return false;
    const uint32_t size = static_cast<uint32_t>(value.size());
    if (!WriteScalar(stream, size)) return false;
    stream.write(value.data(), static_cast<std::streamsize>(value.size()));
    return static_cast<bool>(stream);
}

bool ReadString(std::ifstream& stream, std::string& value) {
    uint32_t size = 0;
    if (!ReadScalar(stream, size) || size > 4096u) return false;
    value.assign(size, '\0');
    if (size > 0) {
        stream.read(&value[0], static_cast<std::streamsize>(size));
    }
    return static_cast<bool>(stream);
}

} // namespace

std::string RgbdPriorRouteFusion::ArchivePath(
    const std::string& beliefRepoDirectory) {
    return (fs::path(beliefRepoDirectory) /
            "rgbd_prior_routes.bin").string();
}

RgbdPriorRoute RgbdPriorRouteFusion::BuildRoute(
    const std::string& routeId,
    const RgbdSurfaceFrameVector& frames,
    const RgbdKeyframeCorrectionVector& corrections) {
    std::unordered_map<const KeyFrame*, const RgbdKeyframeCorrection*>
        byKeyframe;
    byKeyframe.reserve(corrections.size());
    for (const RgbdKeyframeCorrection& correction : corrections) {
        if (!correction.keyframe || correction.support_windows <= 0 ||
            !correction.correction.allFinite()) {
            continue;
        }
        byKeyframe[correction.keyframe] = &correction;
    }

    RgbdPriorRoute route;
    route.route_id = routeId;
    route.frames.reserve(frames.size());
    for (const RgbdSurfaceFrame& source : frames) {
        if (source.points.empty()) continue;
        Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
        const auto found = byKeyframe.find(source.keyframe);
        if (found != byKeyframe.end()) {
            correction = found->second->correction;
        }

        RgbdPriorFrame frame;
        frame.keyframe = source.keyframe;
        frame.source_correction = correction;
        frame.camera_position = Apply(correction, source.camera_position);
        frame.points.reserve(source.points.size());
        frame.weights.reserve(source.points.size());
        for (size_t index = 0; index < source.points.size(); ++index) {
            const Eigen::Vector3f point = Apply(correction, source.points[index]);
            if (!point.allFinite()) continue;
            float weight = index < source.weights.size()
                ? source.weights[index] : 1.0f;
            if (!std::isfinite(weight) || weight <= 0.0f) continue;
            frame.points.push_back(point);
            frame.weights.push_back(std::min(1.0f, weight));
        }
        if (!frame.points.empty() && frame.camera_position.allFinite()) {
            route.frames.push_back(std::move(frame));
        }
    }
    return route;
}

void RgbdPriorRouteFusion::AddOrReplace(
    RgbdPriorRoute route,
    RgbdPriorRouteVector& routes) {
    for (RgbdPriorRoute& existing : routes) {
        if (existing.route_id == route.route_id) {
            existing = std::move(route);
            return;
        }
    }
    routes.push_back(std::move(route));
}

RgbdCameraPathOverlapReport
RgbdPriorRouteFusion::EvaluateCameraPathOverlap(
    const RgbdDensePointVector& sourceCameraPositions,
    const RgbdPriorRouteVector& referenceRoutes,
    const Eigen::Matrix4f& sourceToReference,
    float maximumDistanceM,
    float localReferenceRadiusM) {
    RgbdCameraPathOverlapReport report;
    if (sourceCameraPositions.empty() || referenceRoutes.empty() ||
        !sourceToReference.allFinite() ||
        !std::isfinite(maximumDistanceM) || maximumDistanceM <= 0.0f) {
        return report;
    }

    size_t referenceCount = 0;
    for (const RgbdPriorRoute& route : referenceRoutes) {
        referenceCount += route.frames.size();
    }
    if (referenceCount < 4 || sourceCameraPositions.size() < 4) return report;

    constexpr size_t kMaximumSourcePositions = 5000;
    constexpr size_t kMaximumReferencePositions = 10000;
    const size_t sourceStride = std::max<size_t>(
        1, (sourceCameraPositions.size() + kMaximumSourcePositions - 1) /
               kMaximumSourcePositions);
    const size_t referenceStride = std::max<size_t>(
        1, (referenceCount + kMaximumReferencePositions - 1) /
               kMaximumReferencePositions);

    pcl::PointCloud<pcl::PointXYZ>::Ptr sourceCloud(
        new pcl::PointCloud<pcl::PointXYZ>());
    sourceCloud->reserve(
        std::min(sourceCameraPositions.size(), kMaximumSourcePositions));
    for (size_t index = 0; index < sourceCameraPositions.size();
         index += sourceStride) {
        const Eigen::Vector3f position =
            Apply(sourceToReference, sourceCameraPositions[index]);
        if (position.allFinite()) {
            sourceCloud->emplace_back(position.x(), position.y(), 0.0f);
        }
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr referenceCloud(
        new pcl::PointCloud<pcl::PointXYZ>());
    referenceCloud->reserve(
        std::min(referenceCount, kMaximumReferencePositions));
    size_t flattenedIndex = 0;
    for (const RgbdPriorRoute& route : referenceRoutes) {
        for (const RgbdPriorFrame& frame : route.frames) {
            if (flattenedIndex++ % referenceStride != 0 ||
                !frame.camera_position.allFinite()) {
                continue;
            }
            referenceCloud->emplace_back(
                frame.camera_position.x(), frame.camera_position.y(), 0.0f);
        }
    }
    report.source_positions = static_cast<int>(sourceCloud->size());
    report.reference_positions = static_cast<int>(referenceCloud->size());
    if (sourceCloud->size() < 4 || referenceCloud->size() < 4) return report;

    const float maximumSquared = maximumDistanceM * maximumDistanceM;
    std::vector<float> sourceToReferenceDistances;
    std::vector<float> referenceToSourceDistances;
    auto directed = [maximumSquared](
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& queries,
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& targets,
        std::vector<float>& distances,
        float& overlap,
        float& median) {
        pcl::KdTreeFLANN<pcl::PointXYZ> tree;
        tree.setInputCloud(targets);
        std::vector<int> indices(1);
        std::vector<float> squaredDistances(1);
        distances.reserve(queries->size());
        size_t matching = 0;
        for (const pcl::PointXYZ& query : queries->points) {
            if (tree.nearestKSearch(
                    query, 1, indices, squaredDistances) <= 0 ||
                squaredDistances.empty()) {
                continue;
            }
            const float squared = squaredDistances.front();
            if (!std::isfinite(squared) || squared < 0.0f) continue;
            distances.push_back(std::sqrt(squared));
            if (squared <= maximumSquared) ++matching;
        }
        overlap = queries->empty() ? 0.0f
            : static_cast<float>(matching) /
                  static_cast<float>(queries->size());
        // Keep the complete distance vector: the local reverse score is
        // computed immediately after both directed passes.
        median = QuantileValue(distances, 0.5f);
    };

    directed(sourceCloud, referenceCloud, sourceToReferenceDistances,
             report.forward_overlap, report.forward_median_m);
    directed(referenceCloud, sourceCloud, referenceToSourceDistances,
             report.reverse_overlap, report.reverse_median_m);

    // A short update route is expected to cover only a portion of the
    // archived prior.  Restrict the reverse denominator to the reference
    // positions that lie in a corridor around the transformed source path;
    // otherwise a complete prior route makes every valid partial traversal
    // look bad by construction.  The raw reverse score remains available in
    // report.reverse_overlap for diagnostics and reproducibility.
    const float localRadius = localReferenceRadiusM > 0.0f
        ? localReferenceRadiusM
        : maximumDistanceM;
    report.local_reference_radius_m = localRadius;
    size_t localReferenceCount = 0;
    size_t localMatching = 0;
    for (const float distance : referenceToSourceDistances) {
        if (!std::isfinite(distance) || distance > localRadius) continue;
        ++localReferenceCount;
        if (distance <= maximumDistanceM) ++localMatching;
    }
    const size_t minimumLocalReferenceCount = std::max<size_t>(
        8u, referenceCloud->size() / 50u);
    report.local_reference_positions =
        static_cast<int>(localReferenceCount);
    if (localReferenceCount >= minimumLocalReferenceCount) {
        report.local_reverse_overlap =
            static_cast<float>(localMatching) /
            static_cast<float>(localReferenceCount);
    }
    const float denominator =
        report.forward_overlap + report.local_reverse_overlap;
    report.symmetric_overlap = denominator > 1e-6f
        ? 2.0f * report.forward_overlap * report.local_reverse_overlap /
              denominator
        : 0.0f;
    report.valid = true;
    return report;
}

bool RgbdPriorRouteFusion::Save(
    const std::string& archivePath,
    const RgbdPriorRouteVector& routes) {
    if (routes.empty() || routes.size() > kMaximumRoutes) return false;
    const fs::path destination(archivePath);
    const fs::path directory = destination.parent_path();
    boost::system::error_code error;
    if (!directory.empty()) fs::create_directories(directory, error);
    if (error) {
        std::cerr << "[RGB-D prior fusion] cannot create archive directory: "
                  << error.message() << std::endl;
        return false;
    }

    const fs::path writing(archivePath + ".writing");
    std::ofstream stream(writing.string(), std::ios::binary | std::ios::trunc);
    if (!stream) return false;
    stream.write(kArchiveMagic, sizeof(kArchiveMagic));
    const uint32_t routeCount = static_cast<uint32_t>(routes.size());
    if (!WriteScalar(stream, kArchiveVersion) ||
        !WriteScalar(stream, routeCount)) {
        return false;
    }
    for (const RgbdPriorRoute& route : routes) {
        if (!WriteString(stream, route.route_id) ||
            route.frames.size() > kMaximumFramesPerRoute) {
            return false;
        }
        const uint32_t frameCount = static_cast<uint32_t>(route.frames.size());
        if (!WriteScalar(stream, frameCount)) return false;
        for (const RgbdPriorFrame& frame : route.frames) {
            if (frame.points.size() > kMaximumPointsPerFrame) return false;
            const uint32_t pointCount =
                static_cast<uint32_t>(frame.points.size());
            for (int axis = 0; axis < 3; ++axis) {
                if (!WriteScalar(stream, frame.camera_position[axis])) return false;
            }
            if (!WriteScalar(stream, pointCount)) return false;
            for (size_t index = 0; index < frame.points.size(); ++index) {
                for (int axis = 0; axis < 3; ++axis) {
                    if (!WriteScalar(stream, frame.points[index][axis])) return false;
                }
                const float weight = index < frame.weights.size()
                    ? frame.weights[index] : 1.0f;
                if (!WriteScalar(stream, weight)) return false;
            }
        }
    }
    stream.flush();
    const bool okay = static_cast<bool>(stream);
    stream.close();
    if (!okay) {
        fs::remove(writing, error);
        return false;
    }

    const fs::path backup(archivePath + ".previous");
    fs::remove(backup, error);
    error.clear();
    if (fs::exists(destination, error) && !error) {
        fs::rename(destination, backup, error);
        if (error) {
            fs::remove(writing, error);
            return false;
        }
    }
    error.clear();
    fs::rename(writing, destination, error);
    if (error) {
        boost::system::error_code rollback;
        if (fs::exists(backup, rollback) && !rollback) {
            fs::rename(backup, destination, rollback);
        }
        fs::remove(writing, rollback);
        return false;
    }
    fs::remove(backup, error);
    std::cout << "[RGB-D prior fusion] archive saved: " << archivePath
              << " routes=" << routes.size() << std::endl;
    return true;
}

bool RgbdPriorRouteFusion::Load(
    const std::string& archivePath,
    RgbdPriorRouteVector& routes) {
    std::ifstream stream(archivePath, std::ios::binary);
    if (!stream) return false;
    char magic[sizeof(kArchiveMagic)] = {};
    stream.read(magic, sizeof(magic));
    uint32_t version = 0;
    uint32_t routeCount = 0;
    if (!stream || std::memcmp(magic, kArchiveMagic, sizeof(magic)) != 0 ||
        !ReadScalar(stream, version) || version != kArchiveVersion ||
        !ReadScalar(stream, routeCount) || routeCount == 0 ||
        routeCount > kMaximumRoutes) {
        return false;
    }

    RgbdPriorRouteVector loaded;
    loaded.reserve(routeCount);
    for (uint32_t routeIndex = 0; routeIndex < routeCount; ++routeIndex) {
        RgbdPriorRoute route;
        uint32_t frameCount = 0;
        if (!ReadString(stream, route.route_id) || route.route_id.empty() ||
            !ReadScalar(stream, frameCount) ||
            frameCount > kMaximumFramesPerRoute) {
            return false;
        }
        route.frames.reserve(frameCount);
        for (uint32_t frameIndex = 0; frameIndex < frameCount; ++frameIndex) {
            RgbdPriorFrame frame;
            for (int axis = 0; axis < 3; ++axis) {
                if (!ReadScalar(stream, frame.camera_position[axis])) return false;
            }
            uint32_t pointCount = 0;
            if (!ReadScalar(stream, pointCount) ||
                pointCount > kMaximumPointsPerFrame) {
                return false;
            }
            frame.points.reserve(pointCount);
            frame.weights.reserve(pointCount);
            for (uint32_t pointIndex = 0; pointIndex < pointCount; ++pointIndex) {
                Eigen::Vector3f point;
                float weight = 0.0f;
                for (int axis = 0; axis < 3; ++axis) {
                    if (!ReadScalar(stream, point[axis])) return false;
                }
                if (!ReadScalar(stream, weight) || !point.allFinite() ||
                    !std::isfinite(weight) || weight <= 0.0f) {
                    return false;
                }
                frame.points.push_back(point);
                frame.weights.push_back(std::min(1.0f, weight));
            }
            if (!frame.camera_position.allFinite()) return false;
            route.frames.push_back(std::move(frame));
        }
        loaded.push_back(std::move(route));
    }
    routes = std::move(loaded);
    std::cout << "[RGB-D prior fusion] archive loaded: " << archivePath
              << " routes=" << routes.size() << std::endl;
    return true;
}

RgbdPriorFusionReport RgbdPriorRouteFusion::Optimize(
    RgbdPriorRouteVector& routes,
    const RgbdLocalPoseRefinementConfig& localPoseConfig,
    const RgbdPriorFusionConfig& fusionConfig) {
    RgbdPriorFusionReport report;
    report.routes = static_cast<int>(routes.size());
    if (!fusionConfig.enabled || routes.size() < 2 ||
        fusionConfig.optimization_iterations <= 0 ||
        fusionConfig.correction_fraction <= 0.0f) {
        return report;
    }

    for (int iteration = 0;
         iteration < fusionConfig.optimization_iterations; ++iteration) {
        std::vector<RouteUpdate> updates(routes.size());
        int acceptedThisIteration = 0;
        for (size_t routeIndex = 0; routeIndex < routes.size(); ++routeIndex) {
            const LocalPosePointVector target = BuildTarget(
                routes, routeIndex, fusionConfig);
            updates[routeIndex] = EstimateRouteUpdate(
                routes[routeIndex], target,
                localPoseConfig, fusionConfig);
            const auto& routeReport = updates[routeIndex].report;
            if (routeReport.route_accepted ||
                routeReport.segmented_fallback_accepted) {
                ++acceptedThisIteration;
                ++report.route_updates_accepted;
                if (routeReport.segmented_fallback_accepted) {
                    ++report.segmented_updates_accepted;
                }
                report.windows_accepted += routeReport.route_accepted
                    ? routeReport.windows_accepted
                    : routeReport.segment_windows_accepted;
            }
            std::cout << "[RGB-D prior fusion] iteration=" << iteration
                      << " route=" << routes[routeIndex].route_id
                      << " reference=" << target.size()
                      << " windows=" << routeReport.windows_accepted << "/"
                      << routeReport.windows_total
                      << " guard=" << (routeReport.route_accepted
                            ? "accepted"
                            : (routeReport.segmented_fallback_accepted
                                ? "segmented" : "fallback"))
                      << " residual=" << routeReport.median_before_m
                      << " -> " << routeReport.median_after_m << " m"
                      << std::endl;
        }
        if (acceptedThisIteration == 0) break;

        LocalPosePointVector camerasBefore;
        for (const RgbdPriorRoute& route : routes) {
            for (const RgbdPriorFrame& frame : route.frames) {
                camerasBefore.push_back(frame.camera_position);
            }
        }
        Eigen::Vector3f commonDisplacement = Eigen::Vector3f::Zero();
        Eigen::Vector3f commonRotationVector = Eigen::Vector3f::Zero();

        for (size_t routeIndex = 0; routeIndex < routes.size(); ++routeIndex) {
            RouteUpdate& update = updates[routeIndex];
            RgbdPriorRoute& route = routes[routeIndex];
            if (update.corrections.size() != route.frames.size() ||
                update.support.size() != route.frames.size()) {
                continue;
            }
            for (size_t frameIndex = 0; frameIndex < route.frames.size();
                 ++frameIndex) {
                if (update.support[frameIndex] <= 0) continue;
                RgbdPriorFrame& frame = route.frames[frameIndex];
                const Eigen::Matrix4f applied = DampedCorrection(
                    update.corrections[frameIndex], frame.camera_position,
                    fusionConfig.correction_fraction);
                const float translation =
                    (Apply(applied, frame.camera_position) -
                     frame.camera_position).norm();
                commonDisplacement +=
                    Apply(applied, frame.camera_position) -
                    frame.camera_position;
                Eigen::AngleAxisf appliedRotation(
                    applied.block<3, 3>(0, 0));
                if (std::isfinite(appliedRotation.angle()) &&
                    appliedRotation.axis().allFinite()) {
                    float angle = appliedRotation.angle();
                    if (angle > static_cast<float>(M_PI)) {
                        angle -= 2.0f * static_cast<float>(M_PI);
                    }
                    commonRotationVector += angle * appliedRotation.axis();
                }
                report.maximum_applied_translation_m = std::max(
                    report.maximum_applied_translation_m, translation);
                report.maximum_applied_rotation_deg = std::max(
                    report.maximum_applied_rotation_deg,
                    RotationDegrees(applied));
                frame.camera_position = Apply(
                    applied, frame.camera_position);
                frame.source_correction = applied * frame.source_correction;
                for (Eigen::Vector3f& point : frame.points) {
                    point = Apply(applied, point);
                }
                ++report.frames_corrected;
            }
        }

        // Reciprocal route corrections should preserve the global gauge. A
        // small common rigid component can remain when route lengths differ.
        // Remove the mean applied SE(3) directly; unlike trajectory Kabsch,
        // this remains well-defined for straight or nearly collinear routes.
        Eigen::Matrix4f gauge = Eigen::Matrix4f::Identity();
        if (!camerasBefore.empty()) {
            const float denominator =
                static_cast<float>(camerasBefore.size());
            commonDisplacement /= denominator;
            commonRotationVector /= denominator;
            Eigen::Vector3f pivot = Eigen::Vector3f::Zero();
            for (const Eigen::Vector3f& camera : camerasBefore) pivot += camera;
            pivot /= denominator;

            Eigen::Matrix3f commonRotation = Eigen::Matrix3f::Identity();
            const float angle = commonRotationVector.norm();
            if (std::isfinite(angle) && angle > 1e-8f) {
                commonRotation = Eigen::AngleAxisf(
                    angle, commonRotationVector / angle).toRotationMatrix();
            }
            Eigen::Matrix4f common = Eigen::Matrix4f::Identity();
            common.block<3, 3>(0, 0) = commonRotation;
            common.block<3, 1>(0, 3) =
                pivot + commonDisplacement - commonRotation * pivot;
            if (common.allFinite()) gauge = common.inverse();
        }
        if (gauge.allFinite()) {
            for (RgbdPriorRoute& route : routes) {
                for (RgbdPriorFrame& frame : route.frames) {
                    frame.camera_position = Apply(
                        gauge, frame.camera_position);
                    frame.source_correction = gauge * frame.source_correction;
                    for (Eigen::Vector3f& point : frame.points) {
                        point = Apply(gauge, point);
                    }
                }
            }
        }
        ++report.iterations_run;
    }
    return report;
}

RgbdManhattanYawReport RgbdPriorRouteFusion::RegularizeManhattanYaw(
    RgbdPriorRouteVector& routes,
    const RgbdManhattanYawConfig& config) {
    RgbdManhattanYawReport report;
    report.routes = static_cast<int>(routes.size());
    if (!config.enabled || routes.empty() ||
        config.minimum_frames < 1 ||
        config.maximum_points_per_frame < config.normal_neighbors + 1 ||
        !std::isfinite(config.maximum_yaw_correction_deg) ||
        config.maximum_yaw_correction_deg <= 0.0f ||
        !std::isfinite(config.correction_fraction) ||
        config.correction_fraction <= 0.0f) {
        return report;
    }

    std::vector<std::vector<ManhattanFrameEvidence>> routeEvidence;
    routeEvidence.reserve(routes.size());
    float referenceCosine = 0.0f;
    float referenceSine = 0.0f;
    for (const RgbdPriorRoute& route : routes) {
        std::vector<ManhattanFrameEvidence> evidence;
        evidence.reserve(route.frames.size());
        for (const RgbdPriorFrame& frame : route.frames) {
            ManhattanFrameEvidence item =
                EstimateManhattanFrameEvidence(frame, config);
            ++report.frames_total;
            report.vertical_normals += item.vertical_normals;
            if (item.valid) {
                ++report.frames_with_evidence;
                const float weight = item.strength * static_cast<float>(
                    std::max(1, item.vertical_normals));
                referenceCosine += weight * std::cos(4.0f * item.axis_rad);
                referenceSine += weight * std::sin(4.0f * item.axis_rad);
            }
            evidence.push_back(item);
        }
        routeEvidence.push_back(std::move(evidence));
    }
    if (report.frames_with_evidence < std::max(
            1, config.minimum_frames) ||
        std::hypot(referenceCosine, referenceSine) <= 1e-6f) {
        return report;
    }

    const float referenceAxis = 0.25f * std::atan2(
        referenceSine, referenceCosine);
    report.reference_axis_deg = referenceAxis * 57.2957795131f;
    const float maximumCorrection = config.maximum_yaw_correction_deg /
                                    57.2957795131f;
    const float maximumTransition = std::max(
        0.01f, config.maximum_yaw_transition_deg) / 57.2957795131f;
    const float correctionFraction = std::max(
        0.0f, std::min(1.0f, config.correction_fraction));
    const int temporalRadius = std::max(0, config.temporal_radius_frames);
    const float notAvailable = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> beforeResiduals;
    std::vector<float> afterResiduals;

    for (size_t routeIndex = 0; routeIndex < routes.size(); ++routeIndex) {
        RgbdPriorRoute& route = routes[routeIndex];
        const std::vector<ManhattanFrameEvidence>& evidence =
            routeEvidence[routeIndex];
        std::vector<float> desired(route.frames.size(), notAvailable);
        for (size_t frameIndex = 0; frameIndex < route.frames.size();
             ++frameIndex) {
            const size_t begin = frameIndex > static_cast<size_t>(temporalRadius)
                ? frameIndex - static_cast<size_t>(temporalRadius) : 0u;
            const size_t end = std::min(
                route.frames.size(),
                frameIndex + static_cast<size_t>(temporalRadius) + 1u);
            float cosine = 0.0f;
            float sine = 0.0f;
            float weightSum = 0.0f;
            for (size_t neighbor = begin; neighbor < end; ++neighbor) {
                if (!evidence[neighbor].valid) continue;
                const float distance = static_cast<float>(
                    neighbor > frameIndex ? neighbor - frameIndex
                                          : frameIndex - neighbor);
                const float temporalWeight = 1.0f /
                    (1.0f + distance * distance);
                const float weight = temporalWeight *
                    evidence[neighbor].strength * static_cast<float>(
                        std::max(1, evidence[neighbor].vertical_normals));
                cosine += weight * std::cos(
                    4.0f * evidence[neighbor].axis_rad);
                sine += weight * std::sin(
                    4.0f * evidence[neighbor].axis_rad);
                weightSum += weight;
            }
            if (weightSum <= 1e-6f) continue;
            const float localStrength = std::hypot(cosine, sine) / weightSum;
            if (localStrength < std::max(
                    0.0f, config.minimum_frame_strength)) {
                continue;
            }
            const float localAxis = 0.25f * std::atan2(sine, cosine);
            const float correction = WrapQuarterTurn(
                referenceAxis - localAxis);
            if (!std::isfinite(correction) ||
                std::abs(correction) > maximumCorrection) {
                continue;
            }
            desired[frameIndex] = correctionFraction * correction;
        }

        // Limit temporal shear without choosing either end of the route as
        // the privileged anchor. Averaging forward/backward bounded passes
        // keeps gradual drift while suppressing isolated normal estimates.
        std::vector<float> forward = desired;
        std::vector<float> backward = desired;
        bool havePrevious = false;
        float previous = 0.0f;
        for (size_t index = 0; index < forward.size(); ++index) {
            if (!std::isfinite(forward[index])) continue;
            if (havePrevious) {
                forward[index] = std::max(
                    previous - maximumTransition,
                    std::min(previous + maximumTransition, forward[index]));
            }
            previous = forward[index];
            havePrevious = true;
        }
        havePrevious = false;
        previous = 0.0f;
        for (size_t offset = 0; offset < backward.size(); ++offset) {
            const size_t index = backward.size() - 1u - offset;
            if (!std::isfinite(backward[index])) continue;
            if (havePrevious) {
                backward[index] = std::max(
                    previous - maximumTransition,
                    std::min(previous + maximumTransition, backward[index]));
            }
            previous = backward[index];
            havePrevious = true;
        }

        for (size_t frameIndex = 0; frameIndex < route.frames.size();
             ++frameIndex) {
            if (!std::isfinite(desired[frameIndex])) continue;
            float correction = desired[frameIndex];
            if (std::isfinite(forward[frameIndex]) &&
                std::isfinite(backward[frameIndex])) {
                correction = 0.5f * (
                    forward[frameIndex] + backward[frameIndex]);
            }
            correction = std::max(-maximumCorrection,
                                  std::min(maximumCorrection, correction));
            if (!std::isfinite(correction)) continue;

            if (evidence[frameIndex].valid) {
                const float before = std::abs(WrapQuarterTurn(
                    referenceAxis - evidence[frameIndex].axis_rad));
                beforeResiduals.push_back(before * 57.2957795131f);
                afterResiduals.push_back(std::abs(WrapQuarterTurn(
                    referenceAxis - evidence[frameIndex].axis_rad -
                    correction)) * 57.2957795131f);
            }
            if (std::abs(correction) <= 1e-5f) continue;
            const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
                correction, Eigen::Vector3f::UnitZ()).toRotationMatrix();
            RgbdPriorFrame& frame = route.frames[frameIndex];
            const Eigen::Vector3f pivot = frame.camera_position;
            if (!pivot.allFinite()) continue;
            Eigen::Matrix4f applied = Eigen::Matrix4f::Identity();
            applied.block<3, 3>(0, 0) = rotation;
            applied.block<3, 1>(0, 3) = pivot - rotation * pivot;
            frame.source_correction = applied * frame.source_correction;
            for (Eigen::Vector3f& point : frame.points) {
                if (point.allFinite()) {
                    point = pivot + rotation * (point - pivot);
                }
            }
            ++report.frames_corrected;
            report.maximum_yaw_correction_deg = std::max(
                report.maximum_yaw_correction_deg,
                std::abs(correction) * 57.2957795131f);
        }
    }

    report.applied = report.frames_corrected > 0;
    report.yaw_p90_before_deg = QuantileValue(beforeResiduals, 0.90f);
    report.yaw_p90_after_deg = QuantileValue(afterResiduals, 0.90f);
    return report;
}

RgbdManhattanLateralReport
RgbdPriorRouteFusion::RegularizeManhattanLateralDrift(
    RgbdPriorRouteVector& routes,
    const RgbdManhattanYawConfig& evidenceConfig,
    const RgbdManhattanLateralConfig& config) {
    RgbdManhattanLateralReport report;
    report.routes = static_cast<int>(routes.size());
    for (const RgbdPriorRoute& route : routes) {
        report.frames_total += static_cast<int>(route.frames.size());
    }
    if (!config.enabled || routes.empty() ||
        config.minimum_frames < 2 ||
        config.tangent_radius_frames < 1 ||
        !std::isfinite(config.minimum_segment_length_m) ||
        config.minimum_segment_length_m <= 0.0f ||
        !std::isfinite(config.maximum_heading_residual_deg) ||
        config.maximum_heading_residual_deg <= 0.0f ||
        !std::isfinite(config.maximum_lateral_correction_m) ||
        config.maximum_lateral_correction_m <= 0.0f ||
        !std::isfinite(config.maximum_lateral_transition_m) ||
        config.maximum_lateral_transition_m <= 0.0f ||
        !std::isfinite(config.correction_fraction) ||
        config.correction_fraction <= 0.0f ||
        config.minimum_surface_frames < 2 ||
        !std::isfinite(config.maximum_surface_distance_m) ||
        config.maximum_surface_distance_m <= 0.0f ||
        !std::isfinite(config.minimum_surface_residual_m) ||
        config.minimum_surface_residual_m < 0.0f ||
        !std::isfinite(config.minimum_surface_improvement_ratio) ||
        config.minimum_surface_improvement_ratio < 0.0f ||
        config.minimum_surface_improvement_ratio >= 1.0f ||
        !std::isfinite(config.maximum_surface_tilt_increase_deg) ||
        config.maximum_surface_tilt_increase_deg < 0.0f ||
        !std::isfinite(config.minimum_surface_tilt_deg) ||
        config.minimum_surface_tilt_deg < 0.0f ||
        !std::isfinite(config.minimum_surface_tilt_length_m) ||
        config.minimum_surface_tilt_length_m <= 0.0f ||
        config.minimum_surface_tilt_frames < 3 ||
        !std::isfinite(config.maximum_surface_tilt_correction_m) ||
        config.maximum_surface_tilt_correction_m <= 0.0f ||
        !std::isfinite(config.surface_tilt_correction_fraction) ||
        config.surface_tilt_correction_fraction <= 0.0f ||
        config.surface_tilt_correction_fraction > 1.0f ||
        !std::isfinite(config.minimum_surface_tilt_improvement_deg) ||
        config.minimum_surface_tilt_improvement_deg < 0.0f ||
        !std::isfinite(config.maximum_surface_scatter_increase_m) ||
        config.maximum_surface_scatter_increase_m < 0.0f) {
        return report;
    }

    float referenceCosine = 0.0f;
    float referenceSine = 0.0f;
    int validEvidence = 0;
    for (const RgbdPriorRoute& route : routes) {
        for (const RgbdPriorFrame& frame : route.frames) {
            const ManhattanFrameEvidence evidence =
                EstimateManhattanFrameEvidence(frame, evidenceConfig);
            if (!evidence.valid) continue;
            const float weight = evidence.strength * static_cast<float>(
                std::max(1, evidence.vertical_normals));
            referenceCosine += weight * std::cos(4.0f * evidence.axis_rad);
            referenceSine += weight * std::sin(4.0f * evidence.axis_rad);
            ++validEvidence;
        }
    }
    if (validEvidence < std::max(1, evidenceConfig.minimum_frames) ||
        std::hypot(referenceCosine, referenceSine) <= 1e-6f) {
        return report;
    }

    const float referenceAxis = 0.25f * std::atan2(
        referenceSine, referenceCosine);
    report.reference_axis_deg = referenceAxis * 57.2957795131f;
    const float maximumHeadingResidual =
        std::min(44.0f, config.maximum_heading_residual_deg) /
        57.2957795131f;
    const float maximumCorrection = config.linear_surface_tilt_only
        ? config.maximum_surface_tilt_correction_m
        : config.maximum_lateral_correction_m;
    const float maximumTransition = config.maximum_lateral_transition_m;
    const float correctionFraction = std::max(0.0f, std::min(1.0f,
        config.linear_surface_tilt_only
            ? config.surface_tilt_correction_fraction
            : config.correction_fraction));
    const int tangentRadius = std::max(1, config.tangent_radius_frames);
    const int taperFrames = std::max(0, config.endpoint_taper_frames);
    const int minimumSurfaceFrames = std::max(2,
        config.linear_surface_tilt_only
            ? std::max(config.minimum_surface_frames,
                       config.minimum_surface_tilt_frames)
            : config.minimum_surface_frames);
    const float surfaceBinSize = std::max(
        0.06f, 1.5f * std::max(0.02f, evidenceConfig.normal_voxel_m));
    std::vector<float> beforeResiduals;
    std::vector<float> afterResiduals;
    std::vector<float> surfaceBeforeResiduals;
    std::vector<float> surfaceAfterResiduals;
    std::vector<float> surfaceTiltBeforeResiduals;
    std::vector<float> surfaceTiltAfterResiduals;

    struct StraightSegment {
        size_t begin = 0;
        size_t end = 0;
        int axis = -1;
    };

    for (RgbdPriorRoute& route : routes) {
        const size_t frameCount = route.frames.size();
        if (frameCount < static_cast<size_t>(config.minimum_frames)) continue;
        std::vector<int> labels(frameCount, -1);
        for (size_t index = 0; index < frameCount; ++index) {
            const size_t begin = index > static_cast<size_t>(tangentRadius)
                ? index - static_cast<size_t>(tangentRadius) : 0u;
            const size_t end = std::min(
                frameCount - 1u, index + static_cast<size_t>(tangentRadius));
            const Eigen::Vector2f delta =
                route.frames[end].camera_position.head<2>() -
                route.frames[begin].camera_position.head<2>();
            if (!delta.allFinite() || delta.norm() < 0.20f) continue;
            const float heading = std::atan2(delta.y(), delta.x());
            const float firstResidual = std::abs(WrapHalfTurn(
                heading - referenceAxis));
            const float secondResidual = std::abs(WrapHalfTurn(
                heading - referenceAxis - 0.5f * static_cast<float>(M_PI)));
            const float residual = std::min(firstResidual, secondResidual);
            if (residual <= maximumHeadingResidual) {
                labels[index] = firstResidual <= secondResidual ? 0 : 1;
            }
        }

        // Stops can produce one or two invalid tangent estimates inside an
        // otherwise straight traversal. Bridge only short gaps whose labels
        // agree on both sides; turns remain split into separate segments.
        for (size_t index = 1; index + 1u < frameCount; ++index) {
            if (labels[index] >= 0) continue;
            size_t end = index;
            while (end + 1u < frameCount && labels[end + 1u] < 0 &&
                   end - index < 1u) {
                ++end;
            }
            if (end + 1u < frameCount && labels[index - 1u] >= 0 &&
                labels[index - 1u] == labels[end + 1u]) {
                for (size_t fill = index; fill <= end; ++fill) {
                    labels[fill] = labels[index - 1u];
                }
            }
            index = end;
        }

        std::vector<StraightSegment> segments;
        for (size_t begin = 0; begin < frameCount;) {
            if (labels[begin] < 0) {
                ++begin;
                continue;
            }
            size_t end = begin;
            while (end + 1u < frameCount &&
                   labels[end + 1u] == labels[begin]) {
                ++end;
            }
            if (end - begin + 1u >=
                static_cast<size_t>(config.minimum_frames)) {
                const float axisAngle = referenceAxis +
                    static_cast<float>(labels[begin]) *
                    0.5f * static_cast<float>(M_PI);
                const Eigen::Vector2f axis(std::cos(axisAngle),
                                           std::sin(axisAngle));
                float length = 0.0f;
                for (size_t index = begin + 1u; index <= end; ++index) {
                    const Eigen::Vector2f step =
                        route.frames[index].camera_position.head<2>() -
                        route.frames[index - 1u].camera_position.head<2>();
                    if (step.allFinite()) length += std::abs(step.dot(axis));
                }
                if (length >= config.minimum_segment_length_m) {
                    segments.push_back({begin, end, labels[begin]});
                }
            }
            begin = end + 1u;
        }
        report.segments_detected += static_cast<int>(segments.size());
        if (segments.empty()) continue;

        const Eigen::Vector2f routeCentroidBefore = [&]() {
            Eigen::Vector2f centroid = Eigen::Vector2f::Zero();
            for (const RgbdPriorFrame& frame : route.frames) {
                centroid += frame.camera_position.head<2>();
            }
            return centroid / static_cast<float>(frameCount);
        }();

        for (const StraightSegment& segment : segments) {
            RgbdManhattanLateralSegmentReport segmentReport;
            segmentReport.route_id = route.route_id;
            segmentReport.begin_frame = static_cast<int>(segment.begin);
            segmentReport.end_frame = static_cast<int>(segment.end);
            const float axisAngle = referenceAxis +
                static_cast<float>(segment.axis) *
                0.5f * static_cast<float>(M_PI);
            const Eigen::Vector2f axis(std::cos(axisAngle),
                                       std::sin(axisAngle));
            const Eigen::Vector2f lateral(-axis.y(), axis.x());
            const size_t segmentCount = segment.end - segment.begin + 1u;
            std::vector<float> coordinates;
            std::vector<float> alongCoordinates;
            coordinates.reserve(segmentCount);
            alongCoordinates.reserve(segmentCount);
            for (size_t index = segment.begin; index <= segment.end; ++index) {
                coordinates.push_back(
                    lateral.dot(route.frames[index].camera_position.head<2>()));
                alongCoordinates.push_back(
                    axis.dot(route.frames[index].camera_position.head<2>()));
            }
            const float cameraTarget = RobustLocation(coordinates);
            const auto alongBounds = std::minmax_element(
                alongCoordinates.begin(), alongCoordinates.end());
            const float alongSpan = alongBounds.first !=
                    alongCoordinates.end() &&
                    alongBounds.second != alongCoordinates.end()
                ? *alongBounds.second - *alongBounds.first : 0.0f;
            std::vector<float> taper(segmentCount, 1.0f);
            for (size_t local = 0; local < segmentCount; ++local) {
                if (taperFrames > 0) {
                    const size_t leftDistance = local;
                    const size_t rightDistance = segmentCount - 1u - local;
                    const float left = segment.begin == 0u ? 1.0f
                        : std::min(1.0f, static_cast<float>(leftDistance) /
                                           static_cast<float>(taperFrames));
                    const float right = segment.end + 1u == frameCount ? 1.0f
                        : std::min(1.0f, static_cast<float>(rightDistance) /
                                           static_cast<float>(taperFrames));
                    taper[local] = std::min(left, right);
                }
            }

            std::vector<LateralSurfaceObservation> observations;
            observations.reserve(segmentCount);
            std::array<std::vector<float>, 2> sideCoordinates;
            std::array<std::vector<float>, 2> sideAlongCoordinates;
            std::array<std::vector<float>, 2> sideWeights;
            for (size_t local = 0; local < segmentCount; ++local) {
                const LateralSurfaceObservation observation =
                    EstimateLateralSurfaceObservation(
                        route.frames[segment.begin + local], lateral,
                        evidenceConfig, config.maximum_surface_distance_m,
                        surfaceBinSize, maximumHeadingResidual);
                observations.push_back(observation);
                for (int side = 0; side < 2; ++side) {
                    if (observation.valid[side]) {
                        sideCoordinates[side].push_back(
                            observation.coordinate[side]);
                        sideAlongCoordinates[side].push_back(
                            alongCoordinates[local]);
                        sideWeights[side].push_back(std::sqrt(
                            static_cast<float>(std::max(
                                1, observation.support[side]))));
                    }
                }
            }

            std::array<float, 2> surfaceTargets{{0.0f, 0.0f}};
            std::array<RobustLineFit, 2> surfaceLines;
            std::array<bool, 2> sideSupported{{false, false}};
            std::vector<std::array<bool, 2>> surfaceInliers(segmentCount);
            for (std::array<bool, 2>& item : surfaceInliers) {
                item = {{false, false}};
            }
            for (int side = 0; side < 2; ++side) {
                if (sideCoordinates[side].size() <
                    static_cast<size_t>(minimumSurfaceFrames)) {
                    continue;
                }
                const RobustLineFit preliminaryLine = FitRobustLine(
                    sideAlongCoordinates[side], sideCoordinates[side],
                    sideWeights[side]);
                if (config.linear_surface_tilt_only &&
                    !preliminaryLine.valid) {
                    continue;
                }
                const float preliminaryTarget = config.linear_surface_tilt_only
                    ? preliminaryLine.intercept
                    : RobustLocation(sideCoordinates[side]);
                std::vector<float> deviations;
                deviations.reserve(sideCoordinates[side].size());
                for (size_t index = 0;
                     index < sideCoordinates[side].size(); ++index) {
                    const float target = config.linear_surface_tilt_only
                        ? preliminaryLine.intercept + preliminaryLine.slope *
                            (sideAlongCoordinates[side][index] -
                             preliminaryLine.center)
                        : preliminaryTarget;
                    deviations.push_back(std::abs(
                        sideCoordinates[side][index] - target));
                }
                const float robustScale = 1.4826f *
                    QuantileValue(std::move(deviations), 0.50f);
                const float inlierLimit = std::max(
                    2.5f * surfaceBinSize, 3.0f * robustScale);
                std::vector<float> inliers;
                std::vector<float> inlierAlong;
                std::vector<float> inlierWeights;
                inliers.reserve(sideCoordinates[side].size());
                inlierAlong.reserve(sideCoordinates[side].size());
                inlierWeights.reserve(sideCoordinates[side].size());
                for (size_t index = 0;
                     index < sideCoordinates[side].size(); ++index) {
                    const float target = config.linear_surface_tilt_only
                        ? preliminaryLine.intercept + preliminaryLine.slope *
                            (sideAlongCoordinates[side][index] -
                             preliminaryLine.center)
                        : preliminaryTarget;
                    if (std::abs(sideCoordinates[side][index] - target) <=
                        inlierLimit) {
                        inliers.push_back(sideCoordinates[side][index]);
                        inlierAlong.push_back(
                            sideAlongCoordinates[side][index]);
                        inlierWeights.push_back(sideWeights[side][index]);
                    }
                }
                if (inliers.size() <
                    static_cast<size_t>(minimumSurfaceFrames)) {
                    continue;
                }
                surfaceTargets[side] = RobustLocation(inliers);
                surfaceLines[side] = FitRobustLine(
                    inlierAlong, inliers, inlierWeights);
                if (config.linear_surface_tilt_only &&
                    !surfaceLines[side].valid) {
                    continue;
                }
                for (size_t local = 0; local < segmentCount; ++local) {
                    if (!observations[local].valid[side]) continue;
                    const float target = config.linear_surface_tilt_only
                        ? surfaceLines[side].intercept +
                            surfaceLines[side].slope *
                            (alongCoordinates[local] -
                             surfaceLines[side].center)
                        : surfaceTargets[side];
                    if (std::abs(observations[local].coordinate[side] -
                                 target) <= inlierLimit) {
                        surfaceInliers[local][side] = true;
                    }
                }
                sideSupported[side] = true;
            }

            int surfaceFrameCount = 0;
            std::vector<float> rawDesired(
                segmentCount, std::numeric_limits<float>::quiet_NaN());
            float slopeSum = 0.0f;
            float slopeWeightSum = 0.0f;
            for (size_t local = 0; local < segmentCount; ++local) {
                float weightedCorrection = 0.0f;
                float weightSum = 0.0f;
                for (int side = 0; side < 2; ++side) {
                    if (!sideSupported[side] ||
                        !surfaceInliers[local][side]) {
                        continue;
                    }
                    const float weight = std::sqrt(static_cast<float>(
                        std::max(1, observations[local].support[side])));
                    if (!config.linear_surface_tilt_only) {
                        weightedCorrection += weight * (
                            surfaceTargets[side] -
                            observations[local].coordinate[side]);
                    }
                    weightSum += weight;
                }
                if (weightSum > 1e-6f) {
                    if (!config.linear_surface_tilt_only) {
                        rawDesired[local] =
                            weightedCorrection / weightSum;
                    }
                    ++surfaceFrameCount;
                }
            }
            if (config.linear_surface_tilt_only) {
                for (int side = 0; side < 2; ++side) {
                    if (!sideSupported[side] ||
                        !surfaceLines[side].valid) {
                        continue;
                    }
                    int supportedFrames = 0;
                    for (size_t local = 0; local < segmentCount; ++local) {
                        if (surfaceInliers[local][side]) ++supportedFrames;
                    }
                    const float weight = static_cast<float>(
                        std::max(1, supportedFrames));
                    slopeSum += weight * surfaceLines[side].slope;
                    slopeWeightSum += weight;
                }
                if (slopeWeightSum > 1e-6f) {
                    const float segmentSlope = slopeSum / slopeWeightSum;
                    const float pivotAlong = RobustLocation(alongCoordinates);
                    for (size_t local = 0; local < segmentCount; ++local) {
                        rawDesired[local] = -segmentSlope *
                            (alongCoordinates[local] - pivotAlong);
                    }
                }
            }
            if (surfaceFrameCount < minimumSurfaceFrames) {
                ++report.segments_rejected;
                std::vector<float> pathResiduals;
                pathResiduals.reserve(coordinates.size());
                for (float coordinate : coordinates) {
                    const float residual = std::abs(
                        coordinate - cameraTarget);
                    pathResiduals.push_back(residual);
                    beforeResiduals.push_back(residual);
                    afterResiduals.push_back(residual);
                }
                segmentReport.surface_frames = surfaceFrameCount;
                segmentReport.decision = "insufficient-surface";
                segmentReport.path_p90_before_m =
                    QuantileValue(pathResiduals, 0.90f);
                segmentReport.path_p90_after_m =
                    segmentReport.path_p90_before_m;
                report.segment_reports.push_back(std::move(segmentReport));
                continue;
            }
            ++report.segments_surface_supported;
            report.surface_frames += surfaceFrameCount;

            // Smooth only within the current straight segment. Missing
            // evidence is interpolated across short gaps, while long gaps
            // remain unmodified and are joined by the transition limiter.
            const int smoothingRadius = std::max(1, tangentRadius / 2);
            std::vector<float> smoothedDesired = rawDesired;
            for (size_t local = 0;
                 !config.linear_surface_tilt_only && local < segmentCount;
                 ++local) {
                std::vector<float> neighborhood;
                const size_t begin = local >
                    static_cast<size_t>(smoothingRadius)
                    ? local - static_cast<size_t>(smoothingRadius) : 0u;
                const size_t end = std::min(
                    segmentCount - 1u,
                    local + static_cast<size_t>(smoothingRadius));
                for (size_t neighbor = begin; neighbor <= end; ++neighbor) {
                    if (std::isfinite(rawDesired[neighbor])) {
                        neighborhood.push_back(rawDesired[neighbor]);
                    }
                }
                if (!neighborhood.empty()) {
                    smoothedDesired[local] = RobustLocation(neighborhood);
                }
            }

            const int maximumGap = std::max(2, 2 * tangentRadius);
            const std::vector<float> evidenceDesired = smoothedDesired;
            for (size_t local = 0;
                 !config.linear_surface_tilt_only && local < segmentCount;
                 ++local) {
                if (std::isfinite(evidenceDesired[local])) continue;
                int left = static_cast<int>(local) - 1;
                while (left >= 0 &&
                       !std::isfinite(evidenceDesired[
                           static_cast<size_t>(left)])) {
                    --left;
                }
                size_t right = local + 1u;
                while (right < segmentCount &&
                       !std::isfinite(evidenceDesired[right])) {
                    ++right;
                }
                const bool useLeft = left >= 0 &&
                    static_cast<int>(local) - left <= maximumGap;
                const bool useRight = right < segmentCount &&
                    static_cast<int>(right - local) <= maximumGap;
                if (useLeft && useRight) {
                    const float span = static_cast<float>(
                        static_cast<int>(right) - left);
                    const float alpha = static_cast<float>(
                        static_cast<int>(local) - left) / span;
                    smoothedDesired[local] =
                        (1.0f - alpha) * evidenceDesired[
                            static_cast<size_t>(left)] +
                        alpha * evidenceDesired[right];
                } else if (useLeft) {
                    smoothedDesired[local] = evidenceDesired[
                        static_cast<size_t>(left)];
                } else if (useRight) {
                    smoothedDesired[local] = evidenceDesired[right];
                } else {
                    smoothedDesired[local] = 0.0f;
                }
            }

            std::vector<float> corrections(segmentCount, 0.0f);
            for (size_t local = 0; local < segmentCount; ++local) {
                corrections[local] = std::max(
                    -maximumCorrection,
                    std::min(maximumCorrection,
                        correctionFraction * taper[local] *
                        smoothedDesired[local]));
            }

            auto limitTransitions = [&](std::vector<float>& values) {
                float previous = segment.begin == 0u ? values.front() : 0.0f;
                for (float& value : values) {
                    value = std::max(previous - maximumTransition,
                                     std::min(previous + maximumTransition,
                                              value));
                    previous = value;
                }
                previous = segment.end + 1u == frameCount
                    ? values.back() : 0.0f;
                for (size_t offset = 0; offset < values.size(); ++offset) {
                    const size_t index = values.size() - 1u - offset;
                    values[index] = std::max(
                        previous - maximumTransition,
                        std::min(previous + maximumTransition, values[index]));
                    previous = values[index];
                }
            };
            limitTransitions(corrections);

            // Remove the segment's common lateral translation with the same
            // endpoint taper. This retains the route's coordinate gauge while
            // still removing the varying component responsible for shear.
            float correctionSum = 0.0f;
            float taperSum = 0.0f;
            for (size_t local = 0; local < segmentCount; ++local) {
                correctionSum += corrections[local];
                taperSum += taper[local];
            }
            if (taperSum > 1e-6f) {
                const float gauge = correctionSum / taperSum;
                for (size_t local = 0; local < segmentCount; ++local) {
                    corrections[local] -= gauge * taper[local];
                }
            }
            limitTransitions(corrections);
            for (float& correction : corrections) {
                correction = std::max(
                    -maximumCorrection,
                    std::min(maximumCorrection, correction));
            }
            float candidateMaximumCorrection = 0.0f;
            for (float correction : corrections) {
                if (std::isfinite(correction)) {
                    candidateMaximumCorrection = std::max(
                        candidateMaximumCorrection, std::abs(correction));
                }
            }
            size_t tiltEvaluationMargin = 0u;
            bool tiltEvaluationHasInterior = true;
            if (config.linear_surface_tilt_only) {
                const int transitionFrames = static_cast<int>(std::ceil(
                    candidateMaximumCorrection /
                    std::max(1e-4f, maximumTransition)));
                tiltEvaluationMargin = static_cast<size_t>(std::max(
                    taperFrames, transitionFrames));
                tiltEvaluationHasInterior = segmentCount >=
                    2u * tiltEvaluationMargin +
                    static_cast<size_t>(minimumSurfaceFrames);
            }

            std::vector<float> correctedCoordinates(segmentCount, 0.0f);
            for (size_t local = 0; local < segmentCount; ++local) {
                correctedCoordinates[local] =
                    coordinates[local] + corrections[local];
            }
            const float correctedCameraTarget =
                RobustLocation(correctedCoordinates);
            std::vector<float> segmentPathBefore;
            std::vector<float> segmentPathAfter;
            segmentPathBefore.reserve(segmentCount);
            segmentPathAfter.reserve(segmentCount);
            for (size_t local = 0; local < segmentCount; ++local) {
                segmentPathBefore.push_back(std::abs(
                    coordinates[local] - cameraTarget));
                segmentPathAfter.push_back(std::abs(
                    correctedCoordinates[local] - correctedCameraTarget));
            }

            std::vector<float> segmentSurfaceBefore;
            std::vector<float> segmentSurfaceAfter;
            std::vector<float> segmentSurfaceTiltBefore;
            std::vector<float> segmentSurfaceTiltAfter;
            for (int side = 0; side < 2; ++side) {
                if (!sideSupported[side]) continue;
                std::vector<float> beforeSurfaceCoordinates;
                std::vector<float> correctedSurfaceCoordinates;
                std::vector<float> correctedSurfaceAlong;
                std::vector<float> correctedSurfaceWeights;
                for (size_t local = 0; local < segmentCount; ++local) {
                    if (!surfaceInliers[local][side]) continue;
                    if (config.linear_surface_tilt_only &&
                        (!tiltEvaluationHasInterior ||
                         local < tiltEvaluationMargin ||
                         local + tiltEvaluationMargin >= segmentCount)) {
                        continue;
                    }
                    beforeSurfaceCoordinates.push_back(
                        observations[local].coordinate[side]);
                    correctedSurfaceCoordinates.push_back(
                        observations[local].coordinate[side] +
                        corrections[local]);
                    correctedSurfaceAlong.push_back(alongCoordinates[local]);
                    correctedSurfaceWeights.push_back(std::sqrt(
                        static_cast<float>(std::max(
                            1, observations[local].support[side]))));
                }
                const RobustLineFit beforeLine = FitRobustLine(
                    correctedSurfaceAlong, beforeSurfaceCoordinates,
                    correctedSurfaceWeights);
                const RobustLineFit correctedLine = FitRobustLine(
                    correctedSurfaceAlong, correctedSurfaceCoordinates,
                    correctedSurfaceWeights);
                if (beforeLine.valid && correctedLine.valid) {
                    segmentSurfaceTiltBefore.push_back(
                        std::atan(std::abs(beforeLine.slope)) *
                        57.2957795131f);
                    segmentSurfaceTiltAfter.push_back(
                        std::atan(std::abs(correctedLine.slope)) *
                        57.2957795131f);
                }

                const float correctedSurfaceTarget =
                    RobustLocation(correctedSurfaceCoordinates);
                size_t selected = 0;
                for (size_t local = 0; local < segmentCount; ++local) {
                    if (!surfaceInliers[local][side]) continue;
                    if (config.linear_surface_tilt_only &&
                        (!tiltEvaluationHasInterior ||
                         local < tiltEvaluationMargin ||
                         local + tiltEvaluationMargin >= segmentCount)) {
                        continue;
                    }
                    const float beforeCoordinate =
                        observations[local].coordinate[side];
                    const float afterCoordinate =
                        correctedSurfaceCoordinates[selected++];
                    if (config.linear_surface_tilt_only &&
                        beforeLine.valid && correctedLine.valid) {
                        const float beforeTarget = beforeLine.intercept +
                            beforeLine.slope * (alongCoordinates[local] -
                                                beforeLine.center);
                        const float afterTarget = correctedLine.intercept +
                            correctedLine.slope * (alongCoordinates[local] -
                                                   correctedLine.center);
                        segmentSurfaceBefore.push_back(std::abs(
                            beforeCoordinate - beforeTarget));
                        segmentSurfaceAfter.push_back(std::abs(
                            afterCoordinate - afterTarget));
                    } else {
                        segmentSurfaceBefore.push_back(std::abs(
                            beforeCoordinate - surfaceTargets[side]));
                        segmentSurfaceAfter.push_back(std::abs(
                            afterCoordinate - correctedSurfaceTarget));
                    }
                }
            }
            const float pathBeforeP90 =
                QuantileValue(segmentPathBefore, 0.90f);
            const float pathAfterP90 =
                QuantileValue(segmentPathAfter, 0.90f);
            const float surfaceBeforeP90 =
                QuantileValue(segmentSurfaceBefore, 0.90f);
            const float surfaceAfterP90 =
                QuantileValue(segmentSurfaceAfter, 0.90f);
            const float surfaceTiltBeforeDeg =
                RobustLocation(segmentSurfaceTiltBefore);
            const float surfaceTiltAfterDeg =
                RobustLocation(segmentSurfaceTiltAfter);
            float maximumSurfaceTiltIncreaseDeg = 0.0f;
            const size_t pairedSurfaceTilts = std::min(
                segmentSurfaceTiltBefore.size(),
                segmentSurfaceTiltAfter.size());
            for (size_t index = 0; index < pairedSurfaceTilts; ++index) {
                maximumSurfaceTiltIncreaseDeg = std::max(
                    maximumSurfaceTiltIncreaseDeg,
                    segmentSurfaceTiltAfter[index] -
                        segmentSurfaceTiltBefore[index]);
            }
            const bool sufficientTiltBaseline =
                !config.linear_surface_tilt_only ||
                alongSpan >= config.minimum_surface_tilt_length_m;
            const bool meaningfulSurfaceDrift = sufficientTiltBaseline &&
                (config.linear_surface_tilt_only
                ? !segmentSurfaceTiltBefore.empty() &&
                    surfaceTiltBeforeDeg >= config.minimum_surface_tilt_deg
                : surfaceBeforeP90 >= config.minimum_surface_residual_m);
            const bool surfaceImproved = config.linear_surface_tilt_only
                ? !segmentSurfaceTiltAfter.empty() &&
                    surfaceTiltAfterDeg +
                        config.minimum_surface_tilt_improvement_deg <
                        surfaceTiltBeforeDeg &&
                    surfaceTiltAfterDeg <= surfaceTiltBeforeDeg *
                        (1.0f - config.minimum_surface_improvement_ratio)
                : surfaceAfterP90 + 0.005f < surfaceBeforeP90 &&
                    surfaceAfterP90 <= surfaceBeforeP90 *
                        (1.0f - config.minimum_surface_improvement_ratio);
            const bool surfaceTiltPreserved =
                config.linear_surface_tilt_only ||
                maximumSurfaceTiltIncreaseDeg <=
                    config.maximum_surface_tilt_increase_deg;
            const bool surfaceScatterPreserved =
                !config.linear_surface_tilt_only ||
                surfaceAfterP90 <= surfaceBeforeP90 +
                    config.maximum_surface_scatter_increase_m;
            const bool pathPreserved = pathAfterP90 <= pathBeforeP90 +
                std::max(0.02f, maximumTransition);
            const bool hasCorrection = std::any_of(
                corrections.begin(), corrections.end(),
                [](float value) {
                    return std::isfinite(value) && std::abs(value) > 1e-5f;
                });
            const bool acceptSegment = meaningfulSurfaceDrift &&
                surfaceImproved && surfaceTiltPreserved &&
                surfaceScatterPreserved &&
                pathPreserved && hasCorrection;

            segmentReport.surface_frames = surfaceFrameCount;
            segmentReport.path_p90_before_m = pathBeforeP90;
            segmentReport.path_p90_after_m = pathAfterP90;
            segmentReport.surface_p90_before_m = surfaceBeforeP90;
            segmentReport.surface_p90_after_m = surfaceAfterP90;
            segmentReport.surface_tilt_before_deg = surfaceTiltBeforeDeg;
            segmentReport.surface_tilt_after_deg = surfaceTiltAfterDeg;
            segmentReport.maximum_surface_tilt_increase_deg =
                maximumSurfaceTiltIncreaseDeg;
            segmentReport.maximum_candidate_correction_m =
                candidateMaximumCorrection;

            beforeResiduals.insert(beforeResiduals.end(),
                segmentPathBefore.begin(), segmentPathBefore.end());
            surfaceBeforeResiduals.insert(surfaceBeforeResiduals.end(),
                segmentSurfaceBefore.begin(), segmentSurfaceBefore.end());
            surfaceTiltBeforeResiduals.insert(
                surfaceTiltBeforeResiduals.end(),
                segmentSurfaceTiltBefore.begin(),
                segmentSurfaceTiltBefore.end());
            if (!acceptSegment) {
                ++report.segments_rejected;
                if (!sufficientTiltBaseline) {
                    segmentReport.decision = "surface-baseline-short";
                } else if (!meaningfulSurfaceDrift) {
                    segmentReport.decision = config.linear_surface_tilt_only
                        ? "surface-already-aligned"
                        : "surface-already-straight";
                } else if (!surfaceImproved) {
                    segmentReport.decision = config.linear_surface_tilt_only
                        ? "surface-tilt-not-improved"
                        : "surface-not-improved";
                } else if (!surfaceTiltPreserved) {
                    ++report.segments_tilt_guarded;
                    segmentReport.decision = "surface-tilt-guard";
                } else if (!surfaceScatterPreserved) {
                    segmentReport.decision = "surface-scatter-guard";
                } else if (!pathPreserved) {
                    segmentReport.decision = "path-guard";
                } else {
                    segmentReport.decision = "zero-correction";
                }
                afterResiduals.insert(afterResiduals.end(),
                    segmentPathBefore.begin(), segmentPathBefore.end());
                surfaceAfterResiduals.insert(surfaceAfterResiduals.end(),
                    segmentSurfaceBefore.begin(), segmentSurfaceBefore.end());
                surfaceTiltAfterResiduals.insert(
                    surfaceTiltAfterResiduals.end(),
                    segmentSurfaceTiltBefore.begin(),
                    segmentSurfaceTiltBefore.end());
                report.segment_reports.push_back(std::move(segmentReport));
                continue;
            }
            afterResiduals.insert(afterResiduals.end(),
                segmentPathAfter.begin(), segmentPathAfter.end());
            surfaceAfterResiduals.insert(surfaceAfterResiduals.end(),
                segmentSurfaceAfter.begin(), segmentSurfaceAfter.end());
            surfaceTiltAfterResiduals.insert(
                surfaceTiltAfterResiduals.end(),
                segmentSurfaceTiltAfter.begin(),
                segmentSurfaceTiltAfter.end());

            bool segmentApplied = false;
            for (size_t local = 0; local < segmentCount; ++local) {
                const float correction = corrections[local];
                if (!std::isfinite(correction) ||
                    std::abs(correction) <= 1e-5f) {
                    continue;
                }
                const Eigen::Vector2f translation = lateral * correction;
                RgbdPriorFrame& frame =
                    route.frames[segment.begin + local];
                Eigen::Matrix4f applied = Eigen::Matrix4f::Identity();
                applied(0, 3) = translation.x();
                applied(1, 3) = translation.y();
                frame.source_correction = applied * frame.source_correction;
                frame.camera_position.x() += translation.x();
                frame.camera_position.y() += translation.y();
                for (Eigen::Vector3f& point : frame.points) {
                    if (!point.allFinite()) continue;
                    point.x() += translation.x();
                    point.y() += translation.y();
                }
                segmentApplied = true;
                ++report.frames_corrected;
                report.maximum_lateral_correction_m = std::max(
                    report.maximum_lateral_correction_m,
                    std::abs(correction));
            }
            if (segmentApplied) {
                ++report.segments_corrected;
                segmentReport.accepted = true;
                segmentReport.decision = "accepted";
            } else {
                ++report.segments_rejected;
                segmentReport.decision = "invalid-frame";
            }
            report.segment_reports.push_back(std::move(segmentReport));
        }

        Eigen::Vector2f routeCentroidAfter = Eigen::Vector2f::Zero();
        for (const RgbdPriorFrame& frame : route.frames) {
            routeCentroidAfter += frame.camera_position.head<2>();
        }
        routeCentroidAfter /= static_cast<float>(frameCount);
        report.maximum_route_gauge_shift_m = std::max(
            report.maximum_route_gauge_shift_m,
            (routeCentroidAfter - routeCentroidBefore).norm());
    }

    report.applied = report.frames_corrected > 0;
    report.lateral_p90_before_m = QuantileValue(beforeResiduals, 0.90f);
    report.lateral_p90_after_m = QuantileValue(afterResiduals, 0.90f);
    report.surface_p90_before_m = QuantileValue(
        surfaceBeforeResiduals, 0.90f);
    report.surface_p90_after_m = QuantileValue(
        surfaceAfterResiduals, 0.90f);
    report.surface_tilt_p90_before_deg = QuantileValue(
        surfaceTiltBeforeResiduals, 0.90f);
    report.surface_tilt_p90_after_deg = QuantileValue(
        surfaceTiltAfterResiduals, 0.90f);
    return report;
}

RgbdRackPlaneReport
RgbdPriorRouteFusion::RegularizeManhattanRackPlanes(
    RgbdPriorRouteVector& routes,
    const RgbdManhattanYawConfig& evidenceConfig,
    const RgbdRackPlaneConfig& config) {
    RgbdRackPlaneReport report;
    report.routes = static_cast<int>(routes.size());
    for (const RgbdPriorRoute& route : routes) {
        report.frames_total += static_cast<int>(route.frames.size());
    }

    if (!config.enabled || routes.empty() || config.minimum_frames < 4 ||
        config.tangent_radius_frames < 1 ||
        config.minimum_surface_frames < 3 ||
        config.minimum_samples_per_frame < 6 ||
        config.maximum_points_per_frame < evidenceConfig.normal_neighbors + 1 ||
        !std::isfinite(config.minimum_segment_length_m) ||
        config.minimum_segment_length_m <= 0.0f ||
        !std::isfinite(config.maximum_heading_residual_deg) ||
        config.maximum_heading_residual_deg <= 0.0f ||
        !std::isfinite(config.maximum_surface_distance_m) ||
        config.maximum_surface_distance_m <= 0.0f ||
        !std::isfinite(config.surface_band_m) || config.surface_band_m <= 0.0f ||
        !std::isfinite(config.minimum_surface_span_m) ||
        config.minimum_surface_span_m <= 0.0f ||
        !std::isfinite(config.maximum_lateral_correction_m) ||
        config.maximum_lateral_correction_m <= 0.0f ||
        !std::isfinite(config.maximum_yaw_correction_deg) ||
        config.maximum_yaw_correction_deg <= 0.0f ||
        !std::isfinite(config.maximum_lateral_transition_m) ||
        config.maximum_lateral_transition_m <= 0.0f ||
        !std::isfinite(config.maximum_yaw_transition_deg) ||
        config.maximum_yaw_transition_deg <= 0.0f ||
        !std::isfinite(config.correction_fraction) ||
        config.correction_fraction <= 0.0f ||
        config.correction_fraction > 1.0f ||
        !std::isfinite(config.minimum_residual_m) ||
        config.minimum_residual_m < 0.0f ||
        !std::isfinite(config.minimum_improvement_ratio) ||
        config.minimum_improvement_ratio < 0.0f ||
        config.minimum_improvement_ratio >= 1.0f ||
        !std::isfinite(config.minimum_tilt_deg) ||
        config.minimum_tilt_deg < 0.0f ||
        !std::isfinite(config.minimum_tilt_improvement_deg) ||
        config.minimum_tilt_improvement_deg < 0.0f ||
        !std::isfinite(config.maximum_scatter_increase_m) ||
        config.maximum_scatter_increase_m < 0.0f) {
        return report;
    }

    // Establish the common Manhattan axis from all available frames.  The
    // four-fold representation deliberately makes the result invariant to
    // the sign of a plane normal and to the two parallel rack directions.
    float referenceCosine = 0.0f;
    float referenceSine = 0.0f;
    int validEvidence = 0;
    for (const RgbdPriorRoute& route : routes) {
        for (const RgbdPriorFrame& frame : route.frames) {
            const ManhattanFrameEvidence evidence =
                EstimateManhattanFrameEvidence(frame, evidenceConfig);
            if (!evidence.valid) continue;
            const float weight = evidence.strength * static_cast<float>(
                std::max(1, evidence.vertical_normals));
            referenceCosine += weight * std::cos(4.0f * evidence.axis_rad);
            referenceSine += weight * std::sin(4.0f * evidence.axis_rad);
            ++validEvidence;
        }
    }
    if (validEvidence < std::max(1, evidenceConfig.minimum_frames) ||
        std::hypot(referenceCosine, referenceSine) <= 1e-6f) {
        return report;
    }
    const float referenceAxis = 0.25f * std::atan2(
        referenceSine, referenceCosine);
    report.reference_axis_deg = referenceAxis * 57.2957795131f;

    struct StraightSegment {
        size_t begin = 0;
        size_t end = 0;
        int axis = -1;
    };
    struct RackSample {
        float along = 0.0f;
        float lateral = 0.0f;
        float target = 0.0f;
        float weight = 1.0f;
    };
    struct FrameEstimate {
        bool valid = false;
        float lateral = 0.0f;
        float yaw = 0.0f;
        float weight = 1.0f;
    };
    struct CandidateMetrics {
        bool meaningful = false;
        bool residual_improved = false;
        bool tilt_improved = false;
        bool scatter_preserved = false;
        bool accepted = false;
        float residual_before = 0.0f;
        float residual_after = 0.0f;
        float tilt_before = 0.0f;
        float tilt_after = 0.0f;
        float maximum_lateral = 0.0f;
        float maximum_yaw_deg = 0.0f;
        int samples = 0;
    };

    const float maximumHeadingResidual =
        std::min(44.0f, config.maximum_heading_residual_deg) /
        57.2957795131f;
    const float maximumYaw = config.maximum_yaw_correction_deg /
                             57.2957795131f;
    const float maximumYawTransition = config.maximum_yaw_transition_deg /
                                       57.2957795131f;
    const float surfaceBinSize = std::max(
        0.06f, 1.5f * std::max(0.02f, evidenceConfig.normal_voxel_m));
    const int tangentRadius = std::max(1, config.tangent_radius_frames);
    const int minimumSurfaceFrames = std::max(
        3, config.minimum_surface_frames);
    const int maximumGap = std::max(2, 2 * tangentRadius);

    auto detectSegments = [&](const RgbdPriorRoute& route) {
        std::vector<StraightSegment> segments;
        const size_t frameCount = route.frames.size();
        if (frameCount < static_cast<size_t>(config.minimum_frames)) {
            return segments;
        }
        std::vector<int> labels(frameCount, -1);
        for (size_t index = 0; index < frameCount; ++index) {
            const size_t begin = index > static_cast<size_t>(tangentRadius)
                ? index - static_cast<size_t>(tangentRadius) : 0u;
            const size_t end = std::min(
                frameCount - 1u, index + static_cast<size_t>(tangentRadius));
            const Eigen::Vector2f delta =
                route.frames[end].camera_position.head<2>() -
                route.frames[begin].camera_position.head<2>();
            if (!delta.allFinite() || delta.norm() < 0.20f) continue;
            const float heading = std::atan2(delta.y(), delta.x());
            const float firstResidual = std::abs(WrapHalfTurn(
                heading - referenceAxis));
            const float secondResidual = std::abs(WrapHalfTurn(
                heading - referenceAxis - 0.5f * static_cast<float>(M_PI)));
            if (std::min(firstResidual, secondResidual) <=
                maximumHeadingResidual) {
                labels[index] = firstResidual <= secondResidual ? 0 : 1;
            }
        }
        for (size_t index = 1; index + 1u < frameCount; ++index) {
            if (labels[index] >= 0) continue;
            size_t end = index;
            while (end + 1u < frameCount && labels[end + 1u] < 0 &&
                   end - index < 1u) {
                ++end;
            }
            if (end + 1u < frameCount && labels[index - 1u] >= 0 &&
                labels[index - 1u] == labels[end + 1u]) {
                for (size_t fill = index; fill <= end; ++fill) {
                    labels[fill] = labels[index - 1u];
                }
            }
            index = end;
        }
        for (size_t begin = 0; begin < frameCount;) {
            if (labels[begin] < 0) {
                ++begin;
                continue;
            }
            size_t end = begin;
            while (end + 1u < frameCount &&
                   labels[end + 1u] == labels[begin]) {
                ++end;
            }
            if (end - begin + 1u >=
                static_cast<size_t>(config.minimum_frames)) {
                const float axisAngle = referenceAxis +
                    static_cast<float>(labels[begin]) *
                    0.5f * static_cast<float>(M_PI);
                const Eigen::Vector2f axis(std::cos(axisAngle),
                                           std::sin(axisAngle));
                float length = 0.0f;
                for (size_t index = begin + 1u; index <= end; ++index) {
                    const Eigen::Vector2f step =
                        route.frames[index].camera_position.head<2>() -
                        route.frames[index - 1u].camera_position.head<2>();
                    if (step.allFinite()) length += std::abs(step.dot(axis));
                }
                if (length >= config.minimum_segment_length_m) {
                    segments.push_back({begin, end, labels[begin]});
                }
            }
            begin = end + 1u;
        }
        return segments;
    };

    // Extract only points supported by a locally planar, vertical normal.
    // Selecting around the frame's observed surface coordinate lets this
    // routine follow a rack even when its accumulated drift is wider than the
    // final consensus band.
    auto collectSamples = [&](const RgbdPriorFrame& frame,
                              const Eigen::Vector2f& axis,
                              const Eigen::Vector2f& lateral,
                              float localTarget) {
        std::vector<RackSample> output;
        if (!frame.camera_position.allFinite()) return output;
        LocalPosePointVector points = Downsample(
            LocalPosePointVector(frame.points.begin(), frame.points.end()),
            std::max(0.02f, evidenceConfig.normal_voxel_m),
            std::max(evidenceConfig.normal_neighbors + 1,
                     config.maximum_points_per_frame));
        const int neighbors = std::max(6, evidenceConfig.normal_neighbors);
        if (points.size() < static_cast<size_t>(neighbors + 1)) return output;
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(
            new pcl::PointCloud<pcl::PointXYZ>());
        cloud->reserve(points.size());
        for (const Eigen::Vector3f& point : points) {
            if (point.allFinite()) {
                cloud->emplace_back(point.x(), point.y(), point.z());
            }
        }
        if (cloud->size() < static_cast<size_t>(neighbors + 1)) return output;

        pcl::KdTreeFLANN<pcl::PointXYZ> tree;
        tree.setInputCloud(cloud);
        std::vector<int> indices(static_cast<size_t>(neighbors));
        std::vector<float> squaredDistances(static_cast<size_t>(neighbors));
        const Eigen::Vector2f unitLateral = lateral.normalized();
        const Eigen::Vector2f cameraXY =
            frame.camera_position.head<2>();
        const float cameraCoordinate = unitLateral.dot(cameraXY);
        const float maximumCurvature = std::max(
            1e-4f, evidenceConfig.maximum_normal_curvature);
        const float maximumVerticalZ = std::max(
            0.05f, std::min(0.95f, evidenceConfig.maximum_vertical_normal_z));
        const float minimumAlignment = std::cos(std::max(
            1.0f / 57.2957795131f,
            std::min(44.0f / 57.2957795131f,
                     maximumHeadingResidual)));
        const float minimumDistance = std::max(
            0.25f, 2.0f * std::max(0.02f, evidenceConfig.normal_voxel_m));
        const float maximumDistance = std::max(
            minimumDistance + 0.1f, config.maximum_surface_distance_m);
        const float band = std::max(0.08f, config.surface_band_m);

        for (const pcl::PointXYZ& query : cloud->points) {
            if (tree.nearestKSearch(
                    query, neighbors, indices, squaredDistances) < neighbors) {
                continue;
            }
            Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
            for (int index : indices) {
                const pcl::PointXYZ& point = cloud->points[
                    static_cast<size_t>(index)];
                centroid += Eigen::Vector3f(point.x, point.y, point.z);
            }
            centroid /= static_cast<float>(neighbors);
            Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
            for (int index : indices) {
                const pcl::PointXYZ& point = cloud->points[
                    static_cast<size_t>(index)];
                const Eigen::Vector3f centered =
                    Eigen::Vector3f(point.x, point.y, point.z) - centroid;
                covariance.noalias() += centered * centered.transpose();
            }
            covariance /= static_cast<float>(neighbors);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
            if (solver.info() != Eigen::Success) continue;
            const Eigen::Vector3f eigenvalues = solver.eigenvalues();
            const float total = eigenvalues.sum();
            if (!eigenvalues.allFinite() || total <= 1e-8f ||
                eigenvalues.y() <= 1e-6f) {
                continue;
            }
            Eigen::Vector3f normal = solver.eigenvectors().col(0);
            if (!normal.allFinite() || normal.norm() <= 1e-6f) continue;
            normal.normalize();
            const float curvature = eigenvalues.x() / total;
            if (curvature > maximumCurvature ||
                std::abs(normal.z()) > maximumVerticalZ) {
                continue;
            }
            const Eigen::Vector2f horizontalNormal = normal.head<2>();
            if (horizontalNormal.norm() <= 1e-6f) continue;
            const float alignment = std::abs(
                horizontalNormal.normalized().dot(unitLateral));
            if (alignment < minimumAlignment) continue;

            const Eigen::Vector2f xy(query.x, query.y);
            const float coordinate = unitLateral.dot(xy);
            const float relative = coordinate - cameraCoordinate;
            const float horizontalDistance = (xy - cameraXY).norm();
            if (!std::isfinite(coordinate) ||
                std::abs(coordinate - localTarget) > band ||
                std::abs(relative) < minimumDistance ||
                std::abs(relative) > maximumDistance ||
                horizontalDistance > maximumDistance ||
                query.z < frame.camera_position.z() - 1.2f ||
                query.z > frame.camera_position.z() + 4.5f) {
                continue;
            }
            const float curvatureWeight = std::max(
                0.0f, 1.0f - curvature / maximumCurvature);
            const float verticalWeight = std::max(
                0.0f, 1.0f - std::abs(normal.z()) / maximumVerticalZ);
            const float weight = curvatureWeight * verticalWeight *
                                 alignment * alignment;
            if (weight <= 1e-4f) continue;
            output.push_back({
                axis.dot(xy), coordinate, 0.0f, weight});
        }

        if (output.size() > static_cast<size_t>(config.maximum_points_per_frame)) {
            std::vector<RackSample> limited;
            limited.reserve(static_cast<size_t>(config.maximum_points_per_frame));
            const double stride = static_cast<double>(output.size()) /
                static_cast<double>(config.maximum_points_per_frame);
            for (int index = 0; index < config.maximum_points_per_frame;
                 ++index) {
                limited.push_back(output[std::min(
                    output.size() - 1u,
                    static_cast<size_t>(std::floor(index * stride)))]);
            }
            output.swap(limited);
        }
        return output;
    };

    std::vector<float> aggregateBefore;
    std::vector<float> aggregateAfter;
    std::vector<float> aggregateBeforeTilt;
    std::vector<float> aggregateAfterTilt;

    for (RgbdPriorRoute& route : routes) {
        const std::vector<StraightSegment> segments = detectSegments(route);
        report.segments_detected += static_cast<int>(segments.size());
        if (segments.empty()) continue;
        const size_t frameCount = route.frames.size();
        Eigen::Vector2f routeCentroidBefore = Eigen::Vector2f::Zero();
        for (const RgbdPriorFrame& frame : route.frames) {
            routeCentroidBefore += frame.camera_position.head<2>();
        }
        routeCentroidBefore /= static_cast<float>(frameCount);

        for (const StraightSegment& segment : segments) {
            RgbdRackPlaneSegmentReport segmentReport;
            segmentReport.route_id = route.route_id;
            segmentReport.begin_frame = static_cast<int>(segment.begin);
            segmentReport.end_frame = static_cast<int>(segment.end);
            const float axisAngle = referenceAxis +
                static_cast<float>(segment.axis) *
                0.5f * static_cast<float>(M_PI);
            const Eigen::Vector2f axis(std::cos(axisAngle),
                                       std::sin(axisAngle));
            const Eigen::Vector2f lateral(-axis.y(), axis.x());
            const size_t segmentCount = segment.end - segment.begin + 1u;
            std::vector<float> along(segmentCount, 0.0f);
            std::vector<float> cameraLateral(segmentCount, 0.0f);
            std::vector<float> cameraAlong(segmentCount, 0.0f);
            for (size_t local = 0; local < segmentCount; ++local) {
                const Eigen::Vector2f position =
                    route.frames[segment.begin + local].camera_position.head<2>();
                along[local] = axis.dot(position);
                cameraAlong[local] = along[local];
                cameraLateral[local] = lateral.dot(position);
            }

            std::vector<LateralSurfaceObservation> observations;
            observations.reserve(segmentCount);
            std::array<std::vector<float>, 2> sideCoordinates;
            for (size_t local = 0; local < segmentCount; ++local) {
                const LateralSurfaceObservation observation =
                    EstimateLateralSurfaceObservation(
                        route.frames[segment.begin + local], lateral,
                        evidenceConfig, config.maximum_surface_distance_m,
                        surfaceBinSize, maximumHeadingResidual);
                observations.push_back(observation);
                for (int side = 0; side < 2; ++side) {
                    if (observation.valid[side]) {
                        sideCoordinates[side].push_back(
                            observation.coordinate[side]);
                    }
                }
            }

            std::array<bool, 2> sideSupported{{false, false}};
            std::array<float, 2> sideTargets{{0.0f, 0.0f}};
            for (int side = 0; side < 2; ++side) {
                if (sideCoordinates[side].size() <
                    static_cast<size_t>(minimumSurfaceFrames)) {
                    continue;
                }
                sideTargets[side] = RobustLocation(sideCoordinates[side]);
                sideSupported[side] = std::isfinite(sideTargets[side]);
            }

            std::vector<std::vector<RackSample>> frameSamples(segmentCount);
            int surfaceFrameCount = 0;
            int sampleCount = 0;
            for (size_t local = 0; local < segmentCount; ++local) {
                for (int side = 0; side < 2; ++side) {
                    if (!sideSupported[side] || !observations[local].valid[side]) {
                        continue;
                    }
                    std::vector<RackSample> samples = collectSamples(
                        route.frames[segment.begin + local], axis, lateral,
                        observations[local].coordinate[side]);
                    for (RackSample& sample : samples) {
                        sample.target = sideTargets[side];
                        frameSamples[local].push_back(sample);
                    }
                }
                if (frameSamples[local].size() >=
                    static_cast<size_t>(config.minimum_samples_per_frame)) {
                    ++surfaceFrameCount;
                    sampleCount += static_cast<int>(frameSamples[local].size());
                }
            }
            segmentReport.surface_frames = surfaceFrameCount;
            segmentReport.surface_samples = sampleCount;
            report.surface_frames += surfaceFrameCount;
            report.surface_samples += sampleCount;

            auto rejectSegment = [&](const std::string& reason) {
                ++report.segments_rejected;
                segmentReport.decision = reason;
                report.segment_reports.push_back(std::move(segmentReport));
            };
            if (surfaceFrameCount < minimumSurfaceFrames) {
                rejectSegment("insufficient-rack-frames");
                continue;
            }

            std::vector<FrameEstimate> estimates(segmentCount);
            std::vector<float> validAlong;
            std::vector<float> validLateral;
            std::vector<float> validYaw;
            std::vector<float> validWeights;
            validAlong.reserve(segmentCount);
            validLateral.reserve(segmentCount);
            validYaw.reserve(segmentCount);
            validWeights.reserve(segmentCount);
            for (size_t local = 0; local < segmentCount; ++local) {
                const auto& samples = frameSamples[local];
                if (samples.size() <
                    static_cast<size_t>(config.minimum_samples_per_frame)) {
                    continue;
                }
                float lateralCorrection = 0.0f;
                float yawCorrection = 0.0f;
                for (int iteration = 0; iteration < 3; ++iteration) {
                    std::vector<float> residuals;
                    residuals.reserve(samples.size());
                    for (const RackSample& sample : samples) {
                        const float q = sample.along - cameraAlong[local];
                        residuals.push_back(std::abs(
                            sample.lateral - sample.target +
                            lateralCorrection + yawCorrection * q));
                    }
                    const float scale = std::max(
                        0.015f, 1.4826f * QuantileValue(residuals, 0.50f));
                    const float huber = std::max(0.03f, 2.5f * scale);
                    double s00 = 0.0;
                    double s01 = 0.0;
                    double s11 = 0.0;
                    double b0 = 0.0;
                    double b1 = 0.0;
                    float qMin = std::numeric_limits<float>::infinity();
                    float qMax = -std::numeric_limits<float>::infinity();
                    for (size_t sampleIndex = 0;
                         sampleIndex < samples.size(); ++sampleIndex) {
                        const RackSample& sample = samples[sampleIndex];
                        const float q = sample.along - cameraAlong[local];
                        const float residual = sample.lateral - sample.target +
                            lateralCorrection + yawCorrection * q;
                        const float robustWeight = std::abs(residual) <= huber
                            ? 1.0f : huber / std::max(1e-6f, std::abs(residual));
                        const double weight = sample.weight * robustWeight;
                        s00 += weight;
                        s01 += weight * q;
                        s11 += weight * q * q;
                        b0 += weight * (-residual);
                        b1 += weight * (-residual) * q;
                        qMin = std::min(qMin, q);
                        qMax = std::max(qMax, q);
                    }
                    if (s00 <= 1e-6) break;
                    const bool yawObservable = qMax - qMin >= 0.70f;
                    const double determinant = s00 * s11 - s01 * s01;
                    if (yawObservable && determinant > 1e-8) {
                        lateralCorrection = static_cast<float>(
                            (b0 * s11 - b1 * s01) / determinant);
                        yawCorrection = static_cast<float>(
                            (s00 * b1 - s01 * b0) / determinant);
                    } else {
                        lateralCorrection = static_cast<float>(b0 / s00);
                        yawCorrection = 0.0f;
                    }
                    if (!std::isfinite(lateralCorrection) ||
                        !std::isfinite(yawCorrection)) {
                        lateralCorrection = 0.0f;
                        yawCorrection = 0.0f;
                        break;
                    }
                }
                // A single bad frame must not determine the route trend.
                if (std::abs(lateralCorrection) >
                        2.0f * config.maximum_lateral_correction_m ||
                    std::abs(yawCorrection) > 2.0f * maximumYaw) {
                    continue;
                }
                float weight = 0.0f;
                for (const RackSample& sample : samples) weight += sample.weight;
                estimates[local] = {true, lateralCorrection, yawCorrection,
                                    std::max(1.0f, weight)};
                validAlong.push_back(along[local]);
                validLateral.push_back(lateralCorrection);
                validYaw.push_back(yawCorrection);
                validWeights.push_back(std::max(1.0f, weight));
            }
            if (validAlong.size() < static_cast<size_t>(minimumSurfaceFrames)) {
                rejectSegment("insufficient-pose-estimates");
                continue;
            }

            const auto alongBounds = std::minmax_element(
                validAlong.begin(), validAlong.end());
            const float supportedSpan = *alongBounds.second - *alongBounds.first;
            if (!std::isfinite(supportedSpan) ||
                supportedSpan < config.minimum_surface_span_m) {
                rejectSegment("rack-span-short");
                continue;
            }

            const RobustLineFit lateralLine = FitRobustLine(
                validAlong, validLateral, validWeights);
            const RobustLineFit yawLine = FitRobustLine(
                validAlong, validYaw, validWeights);
            if (!lateralLine.valid && !yawLine.valid) {
                rejectSegment("drift-line-invalid");
                continue;
            }

            std::vector<float> candidateLateral(segmentCount, 0.0f);
            std::vector<float> candidateYaw(segmentCount, 0.0f);
            std::vector<uint8_t> applicable(segmentCount, 0);
            for (size_t local = 0; local < segmentCount; ++local) {
                int nearest = std::numeric_limits<int>::max();
                for (size_t supported = 0; supported < segmentCount;
                     ++supported) {
                    if (!estimates[supported].valid) continue;
                    nearest = std::min(nearest, static_cast<int>(
                        supported > local ? supported - local : local - supported));
                }
                if (nearest > maximumGap) continue;
                applicable[local] = 1;
                if (lateralLine.valid) {
                    candidateLateral[local] = lateralLine.intercept +
                        lateralLine.slope * (along[local] - lateralLine.center);
                } else if (estimates[local].valid) {
                    candidateLateral[local] = estimates[local].lateral;
                }
                if (yawLine.valid) {
                    candidateYaw[local] = yawLine.intercept +
                        yawLine.slope * (along[local] - yawLine.center);
                } else if (estimates[local].valid) {
                    candidateYaw[local] = estimates[local].yaw;
                }
                if (!std::isfinite(candidateLateral[local]) ||
                    !std::isfinite(candidateYaw[local])) {
                    candidateLateral[local] = 0.0f;
                    candidateYaw[local] = 0.0f;
                }
            }

            auto weightedCenter = [&](std::vector<float>& values,
                                      bool angular) {
                float sum = 0.0f;
                float weightSum = 0.0f;
                for (size_t local = 0; local < segmentCount; ++local) {
                    if (!applicable[local]) continue;
                    const float weight = estimates[local].valid
                        ? estimates[local].weight : 1.0f;
                    sum += weight * values[local];
                    weightSum += weight;
                }
                if (weightSum <= 1e-6f) return;
                const float mean = sum / weightSum;
                for (size_t local = 0; local < segmentCount; ++local) {
                    if (applicable[local]) values[local] -= mean;
                }
                (void)angular;
            };
            weightedCenter(candidateLateral, false);
            weightedCenter(candidateYaw, true);

            std::vector<float> taper(segmentCount, 1.0f);
            const int taperFrames = std::max(0, config.endpoint_taper_frames);
            for (size_t local = 0; local < segmentCount; ++local) {
                if (taperFrames <= 0) continue;
                const float left = segment.begin == 0u ? 1.0f :
                    std::min(1.0f, static_cast<float>(local) /
                        static_cast<float>(taperFrames));
                const float right = segment.end + 1u == frameCount ? 1.0f :
                    std::min(1.0f, static_cast<float>(segmentCount - 1u - local) /
                        static_cast<float>(taperFrames));
                taper[local] = std::min(left, right);
            }
            const float fraction = config.correction_fraction;
            for (size_t local = 0; local < segmentCount; ++local) {
                if (!applicable[local]) {
                    candidateLateral[local] = 0.0f;
                    candidateYaw[local] = 0.0f;
                    continue;
                }
                candidateLateral[local] = std::max(
                    -config.maximum_lateral_correction_m,
                    std::min(config.maximum_lateral_correction_m,
                        fraction * taper[local] * candidateLateral[local]));
                candidateYaw[local] = std::max(
                    -maximumYaw, std::min(maximumYaw,
                        fraction * taper[local] * candidateYaw[local]));
            }

            auto limitTransitions = [&](std::vector<float>& values,
                                        float maximumTransition) {
                for (size_t local = 1; local < segmentCount; ++local) {
                    values[local] = std::max(
                        values[local - 1u] - maximumTransition,
                        std::min(values[local - 1u] + maximumTransition,
                                 values[local]));
                }
                for (size_t offset = 1; offset < segmentCount; ++offset) {
                    const size_t local = segmentCount - 1u - offset;
                    values[local] = std::max(
                        values[local + 1u] - maximumTransition,
                        std::min(values[local + 1u] + maximumTransition,
                                 values[local]));
                }
            };
            limitTransitions(candidateLateral,
                             config.maximum_lateral_transition_m);
            limitTransitions(candidateYaw, maximumYawTransition);

            // Re-center after endpoint taper and transition limiting.  This
            // preserves the route's global gauge even when only an interior
            // rack segment is supported.
            weightedCenter(candidateLateral, false);
            weightedCenter(candidateYaw, true);

            auto evaluateCandidate = [&](const std::vector<float>& lateralCorrections,
                                         const std::vector<float>& yawCorrections) {
                CandidateMetrics metrics;
                std::vector<float> residualBefore;
                std::vector<float> residualAfter;
                std::vector<float> alongBefore;
                std::vector<float> lateralBefore;
                std::vector<float> alongAfter;
                std::vector<float> lateralAfter;
                residualBefore.reserve(static_cast<size_t>(sampleCount));
                residualAfter.reserve(static_cast<size_t>(sampleCount));
                alongBefore.reserve(static_cast<size_t>(sampleCount));
                lateralBefore.reserve(static_cast<size_t>(sampleCount));
                alongAfter.reserve(static_cast<size_t>(sampleCount));
                lateralAfter.reserve(static_cast<size_t>(sampleCount));
                float beforeTilt = 0.0f;
                float afterTilt = 0.0f;
                for (size_t local = 0; local < segmentCount; ++local) {
                    for (const RackSample& sample : frameSamples[local]) {
                        const float before = sample.lateral - sample.target;
                        const float q = sample.along - cameraAlong[local];
                        const float relativeLateral =
                            sample.lateral - cameraLateral[local];
                        const float afterCoordinate = cameraLateral[local] +
                            std::sin(yawCorrections[local]) * q +
                            std::cos(yawCorrections[local]) * relativeLateral +
                            lateralCorrections[local];
                        const float after = afterCoordinate - sample.target;
                        residualBefore.push_back(std::abs(before));
                        residualAfter.push_back(std::abs(after));
                        alongBefore.push_back(sample.along);
                        lateralBefore.push_back(sample.lateral);
                        alongAfter.push_back(sample.along);
                        lateralAfter.push_back(afterCoordinate);
                    }
                }
                metrics.samples = static_cast<int>(residualBefore.size());
                metrics.residual_before = QuantileValue(residualBefore, 0.90f);
                metrics.residual_after = QuantileValue(residualAfter, 0.90f);
                const RobustLineFit beforeLine = FitRobustLine(
                    alongBefore, lateralBefore);
                const RobustLineFit afterLine = FitRobustLine(
                    alongAfter, lateralAfter);
                if (beforeLine.valid) {
                    beforeTilt = std::atan(std::abs(beforeLine.slope)) *
                        57.2957795131f;
                }
                if (afterLine.valid) {
                    afterTilt = std::atan(std::abs(afterLine.slope)) *
                        57.2957795131f;
                }
                metrics.tilt_before = beforeTilt;
                metrics.tilt_after = afterTilt;
                for (float value : lateralCorrections) {
                    metrics.maximum_lateral = std::max(
                        metrics.maximum_lateral, std::abs(value));
                }
                for (float value : yawCorrections) {
                    metrics.maximum_yaw_deg = std::max(
                        metrics.maximum_yaw_deg,
                        std::abs(value) * 57.2957795131f);
                }
                metrics.meaningful = metrics.residual_before >=
                        config.minimum_residual_m ||
                    metrics.tilt_before >= config.minimum_tilt_deg;
                metrics.residual_improved = metrics.residual_after + 0.005f <
                        metrics.residual_before &&
                    metrics.residual_after <= metrics.residual_before *
                        (1.0f - config.minimum_improvement_ratio);
                metrics.tilt_improved = metrics.tilt_before >=
                        config.minimum_tilt_deg &&
                    metrics.tilt_after + config.minimum_tilt_improvement_deg <
                        metrics.tilt_before;
                metrics.scatter_preserved = metrics.residual_after <=
                    metrics.residual_before + config.maximum_scatter_increase_m;
                metrics.accepted = metrics.meaningful &&
                    (metrics.residual_improved || metrics.tilt_improved) &&
                    metrics.scatter_preserved && metrics.maximum_lateral > 1e-4f;
                return metrics;
            };

            CandidateMetrics jointMetrics = evaluateCandidate(
                candidateLateral, candidateYaw);
            std::vector<float> translationOnlyYaw(segmentCount, 0.0f);
            CandidateMetrics translationMetrics = evaluateCandidate(
                candidateLateral, translationOnlyYaw);
            CandidateMetrics chosen = jointMetrics;
            const std::vector<float>* chosenYaw = &candidateYaw;
            if (!jointMetrics.accepted && translationMetrics.accepted) {
                chosen = translationMetrics;
                chosenYaw = &translationOnlyYaw;
            } else if (translationMetrics.accepted &&
                       translationMetrics.residual_after <
                           jointMetrics.residual_after) {
                chosen = translationMetrics;
                chosenYaw = &translationOnlyYaw;
            }

            segmentReport.residual_p90_before_m = chosen.residual_before;
            segmentReport.residual_p90_after_m = chosen.residual_after;
            segmentReport.tilt_before_deg = chosen.tilt_before;
            segmentReport.tilt_after_deg = chosen.tilt_after;
            segmentReport.maximum_lateral_correction_m =
                chosen.maximum_lateral;
            segmentReport.maximum_yaw_correction_deg =
                chosen.maximum_yaw_deg;
            aggregateBefore.push_back(chosen.residual_before);
            aggregateAfter.push_back(chosen.residual_after);
            aggregateBeforeTilt.push_back(chosen.tilt_before);
            aggregateAfterTilt.push_back(chosen.tilt_after);

            if (!chosen.accepted) {
                if (!chosen.meaningful) {
                    rejectSegment("rack-plane-already-stable");
                } else if (!chosen.residual_improved && !chosen.tilt_improved) {
                    rejectSegment("rack-plane-not-improved");
                } else if (!chosen.scatter_preserved) {
                    rejectSegment("rack-plane-scatter-guard");
                } else {
                    rejectSegment("rack-plane-zero-correction");
                }
                continue;
            }

            bool appliedAny = false;
            for (size_t local = 0; local < segmentCount; ++local) {
                const float lateralCorrection = candidateLateral[local];
                const float yawCorrection = (*chosenYaw)[local];
                if (!std::isfinite(lateralCorrection) ||
                    !std::isfinite(yawCorrection) ||
                    (std::abs(lateralCorrection) <= 1e-5f &&
                     std::abs(yawCorrection) <= 1e-6f)) {
                    continue;
                }
                RgbdPriorFrame& frame = route.frames[segment.begin + local];
                const Eigen::Vector3f pivot = frame.camera_position;
                const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
                    yawCorrection, Eigen::Vector3f::UnitZ()).toRotationMatrix();
                const Eigen::Vector2f translation2 = lateral * lateralCorrection;
                Eigen::Matrix4f applied = Eigen::Matrix4f::Identity();
                applied.block<3, 3>(0, 0) = rotation;
                applied.block<3, 1>(0, 3) = pivot + Eigen::Vector3f(
                    translation2.x(), translation2.y(), 0.0f) -
                    rotation * pivot;
                if (!applied.allFinite()) continue;
                frame.source_correction = applied * frame.source_correction;
                frame.camera_position = Apply(applied, frame.camera_position);
                for (Eigen::Vector3f& point : frame.points) {
                    if (point.allFinite()) point = Apply(applied, point);
                }
                appliedAny = true;
                ++report.frames_corrected;
                report.maximum_lateral_correction_m = std::max(
                    report.maximum_lateral_correction_m,
                    std::abs(lateralCorrection));
                report.maximum_yaw_correction_deg = std::max(
                    report.maximum_yaw_correction_deg,
                    std::abs(yawCorrection) * 57.2957795131f);
            }
            if (!appliedAny) {
                rejectSegment("rack-plane-invalid-correction");
                continue;
            }
            ++report.segments_corrected;
            segmentReport.accepted = true;
            segmentReport.decision = chosenYaw == &candidateYaw
                ? "accepted-joint" : "accepted-lateral-fallback";
            report.segment_reports.push_back(std::move(segmentReport));
        }

        Eigen::Vector2f routeCentroidAfter = Eigen::Vector2f::Zero();
        for (const RgbdPriorFrame& frame : route.frames) {
            routeCentroidAfter += frame.camera_position.head<2>();
        }
        routeCentroidAfter /= static_cast<float>(frameCount);
        report.maximum_route_gauge_shift_m = std::max(
            report.maximum_route_gauge_shift_m,
            (routeCentroidAfter - routeCentroidBefore).norm());
    }

    report.applied = report.segments_corrected > 0;
    report.residual_p90_before_m = QuantileValue(aggregateBefore, 0.90f);
    report.residual_p90_after_m = QuantileValue(aggregateAfter, 0.90f);
    report.tilt_p90_before_deg = QuantileValue(aggregateBeforeTilt, 0.90f);
    report.tilt_p90_after_deg = QuantileValue(aggregateAfterTilt, 0.90f);
    return report;
}

std::vector<std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>>
RgbdPriorRouteFusion::BuildSeedVoxels(
    const RgbdPriorRouteVector& routes,
    float voxelSize) {
    struct RouteVoxel {
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        float weight = 0.0f;
    };
    struct JointVoxel {
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        float route_weight = 0.0f;
    };
    std::unordered_map<VoxelKey, JointVoxel, VoxelKeyHash> joint;
    for (const RgbdPriorRoute& route : routes) {
        std::unordered_map<VoxelKey, RouteVoxel, VoxelKeyHash> local;
        for (const RgbdPriorFrame& frame : route.frames) {
            for (size_t index = 0; index < frame.points.size(); ++index) {
                const Eigen::Vector3f& point = frame.points[index];
                if (!point.allFinite()) continue;
                float weight = index < frame.weights.size()
                    ? frame.weights[index] : 1.0f;
                if (!std::isfinite(weight) || weight <= 0.0f) continue;
                auto& voxel = local[MapUpdater::PointToVoxel(point, voxelSize)];
                voxel.sum += std::min(1.0f, weight) * point;
                voxel.weight += std::min(1.0f, weight);
            }
        }
        for (const auto& item : local) {
            if (item.second.weight <= 0.0f) continue;
            const float routeWeight = std::min(1.0f, item.second.weight);
            auto& voxel = joint[item.first];
            voxel.sum += routeWeight *
                (item.second.sum / item.second.weight);
            voxel.route_weight += routeWeight;
        }
    }

    std::vector<std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>> seeds;
    seeds.reserve(joint.size());
    for (const auto& item : joint) {
        if (item.second.route_weight <= 0.0f) continue;
        seeds.emplace_back(
            item.first,
            item.second.sum / item.second.route_weight,
            cv::Mat());
    }
    std::sort(seeds.begin(), seeds.end(),
        [](const std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>& left,
           const std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>& right) {
            const VoxelKey& a = std::get<0>(left);
            const VoxelKey& b = std::get<0>(right);
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            return a.z < b.z;
        });
    return seeds;
}

} // namespace ORB_SLAM3
