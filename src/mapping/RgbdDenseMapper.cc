#include "RgbdDenseMapper.h"

#include "BeliefMap.h"
#include "CameraModels/GeometricCamera.h"
#include "FrameInput.h"
#include "ImuInput.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapUpdater.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>

#include <Eigen/Geometry>

#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ORB_SLAM3 {
namespace {

struct OccupiedAccumulator {
    Eigen::Vector3f sum = Eigen::Vector3f::Zero();
    int count = 0;
    float weight_sum = 0.0f;
    int views = 0;
    int last_view = -1;
};

struct FreeAccumulator {
    Eigen::Vector3f direction_sum = Eigen::Vector3f::Zero();
    int views = 0;
    int last_view = -1;
    int projected_free_views = 0;
    int projected_occupied_views = 0;
    uint8_t source_mask = 0;
};

struct PriorProbeView {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    KeyFrame* keyframe = nullptr;
    cv::Mat depth;
    Eigen::Matrix4f T_global_to_camera = Eigen::Matrix4f::Identity();
    Eigen::Vector3f camera_position = Eigen::Vector3f::Zero();
    float scale_x = 1.0f;
    float scale_y = 1.0f;
};

using PriorProbeViewVector = std::vector<
    PriorProbeView, Eigen::aligned_allocator<PriorProbeView>>;

bool ValidConfig(const RgbdDenseConfig& config) {
    return std::isfinite(config.voxel_size) && config.voxel_size > 0.0f &&
           std::isfinite(config.depth_map_factor) && config.depth_map_factor > 0.0f &&
           std::isfinite(config.min_depth_m) && config.min_depth_m >= 0.0f &&
           std::isfinite(config.max_depth_m) &&
           config.max_depth_m > config.min_depth_m &&
           config.surface_pixel_step > 0 && config.free_pixel_step > 0;
}

float DepthMeters(const cv::Mat& depth, int y, int x, float factor) {
    float raw = std::numeric_limits<float>::quiet_NaN();
    if (depth.type() == CV_8UC1) raw = static_cast<float>(depth.at<uint8_t>(y, x));
    else if (depth.type() == CV_16UC1) raw = static_cast<float>(depth.at<uint16_t>(y, x));
    else if (depth.type() == CV_32FC1) raw = depth.at<float>(y, x);
    if (!std::isfinite(raw) || raw <= 0.0f) return -1.0f;
    return raw / factor;
}

bool IsDepthEdge(const cv::Mat& depth, int y, int x, float center,
                 const RgbdDenseConfig& config) {
    if (x <= 0 || y <= 0 || x + 1 >= depth.cols || y + 1 >= depth.rows) return true;
    const int offsets[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    const float threshold = std::max(config.edge_absolute_m,
                                     config.edge_relative * center);
    for (const auto& offset : offsets) {
        const float neighbor = DepthMeters(
            depth, y + offset[1], x + offset[0], config.depth_map_factor);
        if (neighbor <= 0.0f) return true;
        if (std::abs(neighbor - center) > threshold) return true;
    }
    return false;
}

float DistortionCoefficient(const cv::Mat& coefficients, int index) {
    if (coefficients.empty() || index < 0 ||
        index >= static_cast<int>(coefficients.total())) {
        return 0.0f;
    }
    if (coefficients.depth() == CV_32F) {
        return coefficients.ptr<float>()[index];
    }
    if (coefficients.depth() == CV_64F) {
        return static_cast<float>(coefficients.ptr<double>()[index]);
    }
    return 0.0f;
}

Eigen::Vector3f Apply(const Eigen::Matrix4f& transform,
                      const Eigen::Vector3f& point);

bool ProjectPriorVoxel(const PriorProbeView& view,
                       const Eigen::Vector3f& global,
                       int border,
                       float& pixelX,
                       float& pixelY,
                       float& expectedDepth) {
    if (!view.keyframe || !view.keyframe->mpCamera ||
        view.depth.empty() || !global.allFinite()) {
        return false;
    }
    const Eigen::Vector3f camera = Apply(
        view.T_global_to_camera, global);
    if (!camera.allFinite() || camera.z() <= 1e-4f) return false;
    expectedDepth = camera.z();

    Eigen::Vector2f trackingPixel;
    if (view.keyframe->mpCamera->GetType() ==
        GeometricCamera::CAM_PINHOLE) {
        const float xn = camera.x() / camera.z();
        const float yn = camera.y() / camera.z();
        const float r2 = xn * xn + yn * yn;
        const float r4 = r2 * r2;
        const float r6 = r4 * r2;
        const float k1 = DistortionCoefficient(view.keyframe->mDistCoef, 0);
        const float k2 = DistortionCoefficient(view.keyframe->mDistCoef, 1);
        const float p1 = DistortionCoefficient(view.keyframe->mDistCoef, 2);
        const float p2 = DistortionCoefficient(view.keyframe->mDistCoef, 3);
        const float k3 = DistortionCoefficient(view.keyframe->mDistCoef, 4);
        const float radial = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
        const float xd = xn * radial + 2.0f * p1 * xn * yn +
                         p2 * (r2 + 2.0f * xn * xn);
        const float yd = yn * radial + p1 * (r2 + 2.0f * yn * yn) +
                         2.0f * p2 * xn * yn;
        trackingPixel = Eigen::Vector2f(
            view.keyframe->fx * xd + view.keyframe->cx,
            view.keyframe->fy * yd + view.keyframe->cy);
    } else {
        trackingPixel = view.keyframe->mpCamera->project(camera);
    }
    if (!trackingPixel.allFinite()) return false;
    pixelX = trackingPixel.x() * view.scale_x;
    pixelY = trackingPixel.y() * view.scale_y;
    return pixelX >= static_cast<float>(border) &&
           pixelY >= static_cast<float>(border) &&
           pixelX < static_cast<float>(view.depth.cols - border) &&
           pixelY < static_cast<float>(view.depth.rows - border);
}

bool RobustPatchDepth(const cv::Mat& depth,
                      float pixelX,
                      float pixelY,
                      const RgbdDenseConfig& config,
                      float& measuredDepth) {
    const int radius = std::max(0, config.prior_probe_patch_radius_px);
    const int centerX = static_cast<int>(std::lround(pixelX));
    const int centerY = static_cast<int>(std::lround(pixelY));
    std::vector<float> values;
    values.reserve(static_cast<size_t>((2 * radius + 1) *
                                       (2 * radius + 1)));
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const int x = centerX + dx;
            const int y = centerY + dy;
            if (x < 0 || y < 0 || x >= depth.cols || y >= depth.rows) {
                continue;
            }
            const float value = DepthMeters(
                depth, y, x, config.depth_map_factor);
            if (value >= config.min_depth_m && value <= config.max_depth_m) {
                values.push_back(value);
            }
        }
    }
    const size_t minimumSamples = radius > 0 ? 3u : 1u;
    if (values.size() < minimumSamples) return false;
    std::sort(values.begin(), values.end());
    measuredDepth = values[values.size() / 2];
    const float edgeThreshold = std::max(
        config.edge_absolute_m,
        config.edge_relative * measuredDepth);
    // A projected old voxel on a foreground boundary is ambiguous.  Rejecting
    // the patch here prevents a neighbouring background depth from carving it.
    return values.back() - values.front() <= edgeThreshold;
}

cv::Mat BuildCameraRayLookup(const KeyFrame& keyframe,
                             const cv::Size& depthSize,
                             const RgbdDenseConfig& config,
                             int extraPixelStep = 0) {
    cv::Mat rays(depthSize, CV_32FC2,
                 cv::Scalar(std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::quiet_NaN()));
    if (depthSize.width <= 0 || depthSize.height <= 0) return rays;

    const int trackingWidth = config.tracking_image_width > 0
        ? config.tracking_image_width : depthSize.width;
    const int trackingHeight = config.tracking_image_height > 0
        ? config.tracking_image_height : depthSize.height;
    const float sx = static_cast<float>(depthSize.width) /
                     static_cast<float>(trackingWidth);
    const float sy = static_cast<float>(depthSize.height) /
                     static_cast<float>(trackingHeight);
    const float fx = keyframe.fx * sx;
    const float fy = keyframe.fy * sy;
    const float cx = keyframe.cx * sx;
    const float cy = keyframe.cy * sy;
    if (!std::isfinite(fx) || !std::isfinite(fy) ||
        !std::isfinite(cx) || !std::isfinite(cy) ||
        std::abs(fx) <= 1e-6f || std::abs(fy) <= 1e-6f) {
        return rays;
    }

    std::vector<cv::Point2f> pixels;
    std::vector<int> offsets;
    std::vector<uint8_t> selected(
        static_cast<size_t>(depthSize.area()), static_cast<uint8_t>(0));
    const auto addPixel = [&](int x, int y) {
        if (x < 0 || y < 0 || x >= depthSize.width ||
            y >= depthSize.height) {
            return;
        }
        const int offset = y * depthSize.width + x;
        if (selected[static_cast<size_t>(offset)] != 0) return;
        selected[static_cast<size_t>(offset)] = 1;
        pixels.emplace_back(static_cast<float>(x), static_cast<float>(y));
        offsets.push_back(offset);
    };
    const auto addGrid = [&](int step) {
        for (int y = 1; y + 1 < depthSize.height; y += step) {
            for (int x = 1; x + 1 < depthSize.width; x += step) {
                addPixel(x, y);
                if (config.incidence_weighting) {
                    addPixel(x - 1, y);
                    addPixel(x + 1, y);
                    addPixel(x, y - 1);
                    addPixel(x, y + 1);
                }
            }
        }
    };
    addGrid(config.surface_pixel_step);
    addGrid(config.free_pixel_step);
    if (extraPixelStep > 0) addGrid(extraPixelStep);
    if (pixels.empty()) return rays;

    std::vector<cv::Point2f> normalized;
    const cv::Mat cameraMatrix = (cv::Mat_<float>(3, 3) <<
        fx, 0.0f, cx,
        0.0f, fy, cy,
        0.0f, 0.0f, 1.0f);
    try {
        cv::undistortPoints(pixels, normalized, cameraMatrix,
                            keyframe.mDistCoef);
    } catch (const cv::Exception& exception) {
        std::cerr << "[RgbdDenseMapper] 像素去畸变失败："
                  << exception.what() << std::endl;
        return rays;
    }
    if (normalized.size() != pixels.size()) return rays;

    for (size_t i = 0; i < normalized.size(); ++i) {
        const cv::Point2f& ray = normalized[i];
        if (!std::isfinite(ray.x) || !std::isfinite(ray.y)) continue;
        const int offset = offsets[i];
        rays.at<cv::Vec2f>(offset / depthSize.width,
                           offset % depthSize.width) = cv::Vec2f(ray.x, ray.y);
    }
    return rays;
}

bool IncidenceWeight(const cv::Mat& depth,
                     const cv::Mat& cameraRays,
                     int y,
                     int x,
                     const RgbdDenseConfig& config,
                     float& weight) {
    weight = 1.0f;
    if (!config.incidence_weighting) return true;
    if (x <= 0 || y <= 0 || x + 1 >= depth.cols || y + 1 >= depth.rows) {
        return false;
    }
    const int coordinates[4][2] = {
        {x - 1, y}, {x + 1, y}, {x, y - 1}, {x, y + 1}
    };
    Eigen::Vector3f points[4];
    for (int index = 0; index < 4; ++index) {
        const int px = coordinates[index][0];
        const int py = coordinates[index][1];
        const float z = DepthMeters(
            depth, py, px, config.depth_map_factor);
        const cv::Vec2f ray = cameraRays.at<cv::Vec2f>(py, px);
        if (z <= 0.0f || !std::isfinite(ray[0]) || !std::isfinite(ray[1])) {
            return false;
        }
        points[index] = Eigen::Vector3f(ray[0] * z, ray[1] * z, z);
    }
    const float centerDepth = DepthMeters(
        depth, y, x, config.depth_map_factor);
    const cv::Vec2f centerRay = cameraRays.at<cv::Vec2f>(y, x);
    if (centerDepth <= 0.0f ||
        !std::isfinite(centerRay[0]) || !std::isfinite(centerRay[1])) {
        return false;
    }
    const Eigen::Vector3f center(
        centerRay[0] * centerDepth,
        centerRay[1] * centerDepth,
        centerDepth);
    weight = RgbdDenseMapper::ComputeIncidenceWeight(
        center, points[0], points[1], points[2], points[3],
        config.minimum_incidence_cosine,
        config.full_weight_incidence_cosine,
        config.minimum_incidence_weight);
    return weight > 0.0f;
}

Eigen::Vector3f Apply(const Eigen::Matrix4f& transform,
                      const Eigen::Vector3f& point) {
    const Eigen::Vector4f homogeneous(point.x(), point.y(), point.z(), 1.0f);
    const Eigen::Vector4f output = transform * homogeneous;
    const float w = std::abs(output.w()) > 1e-9f ? output.w() : 1.0f;
    return output.head<3>() / w;
}

float Quantile(std::vector<float> values, float quantile) {
    values.erase(std::remove_if(values.begin(), values.end(),
        [](float value) { return !std::isfinite(value); }), values.end());
    if (values.empty()) return 0.0f;
    std::sort(values.begin(), values.end());
    const float q = std::max(0.0f, std::min(1.0f, quantile));
    const float index = q * static_cast<float>(values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(index));
    const size_t upper = std::min(values.size() - 1, lower + 1);
    const float alpha = index - static_cast<float>(lower);
    return (1.0f - alpha) * values[lower] + alpha * values[upper];
}

float RotationDegrees(const Eigen::Matrix3f& rotation) {
    Eigen::Quaternionf quaternion(rotation);
    if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f) {
        return std::numeric_limits<float>::infinity();
    }
    quaternion.normalize();
    const float cosine = std::max(-1.0f, std::min(1.0f,
        std::abs(quaternion.w())));
    return 2.0f * std::acos(cosine) * 57.2957795131f;
}

std::vector<KeyFrame*> SortedKeyframes(
    Map* map, bool includeRecoveryKeyframes, int* recoverySkipped = nullptr) {
    std::vector<KeyFrame*> keyframes;
    if (recoverySkipped) *recoverySkipped = 0;
    if (!map) return keyframes;
    for (KeyFrame* keyframe : map->GetAllKeyFrames()) {
        if (!keyframe || keyframe->isBad()) continue;
        if (!includeRecoveryKeyframes && keyframe->mbRgbdRecoveryKeyFrame) {
            if (recoverySkipped) ++(*recoverySkipped);
            continue;
        }
        keyframes.push_back(keyframe);
    }
    std::sort(keyframes.begin(), keyframes.end(),
        [](const KeyFrame* left, const KeyFrame* right) {
            if (left->mTimeStamp != right->mTimeStamp)
                return left->mTimeStamp < right->mTimeStamp;
            return left->mnId < right->mnId;
        });
    return keyframes;
}

int SourceFrameIndex(double timestamp,
                     double sourceFps,
                     const RgbdDenseConfig& config) {
    if (!config.source_frame_timestamps.empty()) {
        return FrameTimestampSequence::NearestIndex(
            config.source_frame_timestamps, timestamp);
    }
    if (!std::isfinite(timestamp) || !std::isfinite(sourceFps) ||
        sourceFps <= 0.0) {
        return -1;
    }
    return static_cast<int>(std::llround(timestamp * sourceFps));
}

} // namespace

RgbdDenseMapper::RgbdDenseMapper(RgbdDenseConfig config)
    : mConfig(std::move(config)) {}

Eigen::Vector3f RgbdDenseMapper::BackProjectPixel(
    int x, int y, float depth, float fx, float fy, float cx, float cy) {
    return Eigen::Vector3f((static_cast<float>(x) - cx) * depth / fx,
                           (static_cast<float>(y) - cy) * depth / fy,
                           depth);
}

float RgbdDenseMapper::ComputeIncidenceWeight(
    const Eigen::Vector3f& center,
    const Eigen::Vector3f& left,
    const Eigen::Vector3f& right,
    const Eigen::Vector3f& up,
    const Eigen::Vector3f& down,
    float minimumCosine,
    float fullWeightCosine,
    float minimumWeight) {
    if (!center.allFinite() || !left.allFinite() || !right.allFinite() ||
        !up.allFinite() || !down.allFinite()) {
        return -1.0f;
    }
    Eigen::Vector3f normal = (right - left).cross(down - up);
    const float normalNorm = normal.norm();
    const float viewingNorm = center.norm();
    if (!std::isfinite(normalNorm) || !std::isfinite(viewingNorm) ||
        normalNorm <= 1e-8f || viewingNorm <= 1e-8f) {
        return -1.0f;
    }
    normal /= normalNorm;
    const float cosine = std::abs(normal.dot(center / viewingNorm));
    const float minimum = std::max(
        0.0f, std::min(0.99f, minimumCosine));
    if (!std::isfinite(cosine) || cosine < minimum) return -1.0f;
    const float full = std::max(
        minimum + 1e-3f, std::min(1.0f, fullWeightCosine));
    const float normalized = std::max(
        0.0f, std::min(1.0f, (cosine - minimum) / (full - minimum)));
    const float floor = std::max(
        0.0f, std::min(1.0f, minimumWeight));
    return floor + (1.0f - floor) * normalized;
}

std::vector<VoxelKey> RgbdDenseMapper::TraceFreeVoxels(
    const Eigen::Vector3f& origin,
    const Eigen::Vector3f& surface,
    float voxelSize,
    float surfaceMargin) {
    std::vector<VoxelKey> output;
    if (!origin.allFinite() || !surface.allFinite() || voxelSize <= 0.0f) return output;
    const Eigen::Vector3f ray = surface - origin;
    const float length = ray.norm();
    const float stop = length - std::max(surfaceMargin, 1.25f * voxelSize);
    if (!std::isfinite(length) || stop <= voxelSize * 0.5f) return output;

    const Eigen::Vector3f direction = ray / length;
    const float step = std::max(0.5f * voxelSize, 0.01f);
    VoxelKey previous{std::numeric_limits<int>::max(),
                      std::numeric_limits<int>::max(),
                      std::numeric_limits<int>::max()};
    for (float distance = 0.5f * voxelSize; distance < stop; distance += step) {
        const VoxelKey key = MapUpdater::PointToVoxel(
            origin + direction * distance, voxelSize);
        if (key == previous) continue;
        output.push_back(key);
        previous = key;
    }
    return output;
}

Eigen::Matrix4f RgbdDenseMapper::ApplyPoseCorrection(
    const Eigen::Matrix4f& T_camera_to_global,
    const Eigen::Matrix4f& correction) {
    if (!T_camera_to_global.allFinite() || !correction.allFinite()) {
        return Eigen::Matrix4f::Constant(
            std::numeric_limits<float>::quiet_NaN());
    }
    return correction * T_camera_to_global;
}

RgbdPoseMatrixVector RgbdDenseMapper::EstimatePlanarPoseCorrections(
    const RgbdPoseMatrixVector& cameraToGlobal,
    const RgbdPlanarPoseConfig& config,
    RgbdPlanarPoseReport* report) {
    RgbdPlanarPoseReport localReport;
    localReport.keyframes_total = static_cast<int>(cameraToGlobal.size());
    RgbdPoseMatrixVector corrections(
        cameraToGlobal.size(), Eigen::Matrix4f::Identity());
    if (report) *report = localReport;
    if (!config.enabled || cameraToGlobal.size() < static_cast<size_t>(
            std::max(3, config.minimum_keyframes)) ||
        !std::isfinite(config.maximum_height_correction_m) ||
        config.maximum_height_correction_m <= 0.0f ||
        !std::isfinite(config.maximum_tilt_correction_deg) ||
        config.maximum_tilt_correction_deg < 0.0f) {
        return corrections;
    }

    std::vector<float> heights;
    std::vector<float> localGravityX;
    std::vector<float> localGravityY;
    std::vector<float> localGravityZ;
    heights.reserve(cameraToGlobal.size());
    localGravityX.reserve(cameraToGlobal.size());
    localGravityY.reserve(cameraToGlobal.size());
    localGravityZ.reserve(cameraToGlobal.size());
    const Eigen::Vector3f gravity = Eigen::Vector3f::UnitZ();
    for (const Eigen::Matrix4f& pose : cameraToGlobal) {
        if (!pose.allFinite()) continue;
        const Eigen::Matrix3f rotation = pose.block<3, 3>(0, 0);
        Eigen::Vector3f localGravity = rotation.transpose() * gravity;
        const float norm = localGravity.norm();
        if (!localGravity.allFinite() || norm <= 1e-6f) continue;
        localGravity /= norm;
        heights.push_back(pose(2, 3));
        localGravityX.push_back(localGravity.x());
        localGravityY.push_back(localGravity.y());
        localGravityZ.push_back(localGravity.z());
    }
    if (heights.size() < static_cast<size_t>(
            std::max(3, config.minimum_keyframes))) {
        return corrections;
    }

    const float referenceHeight = Quantile(heights, 0.50f);
    Eigen::Vector3f referenceLocalGravity(
        Quantile(localGravityX, 0.50f),
        Quantile(localGravityY, 0.50f),
        Quantile(localGravityZ, 0.50f));
    if (!referenceLocalGravity.allFinite() ||
        referenceLocalGravity.norm() <= 1e-6f) {
        return corrections;
    }
    referenceLocalGravity.normalize();

    std::vector<float> correctedHeights;
    std::vector<float> tiltBefore;
    std::vector<float> tiltAfter;
    correctedHeights.reserve(cameraToGlobal.size());
    tiltBefore.reserve(cameraToGlobal.size());
    tiltAfter.reserve(cameraToGlobal.size());
    const float maximumTiltRadians = config.maximum_tilt_correction_deg *
                                     static_cast<float>(M_PI / 180.0);
    for (size_t index = 0; index < cameraToGlobal.size(); ++index) {
        const Eigen::Matrix4f& pose = cameraToGlobal[index];
        if (!pose.allFinite()) continue;
        const Eigen::Matrix3f cameraRotation = pose.block<3, 3>(0, 0);
        const Eigen::Vector3f cameraPosition = pose.block<3, 1>(0, 3);
        Eigen::Vector3f currentGravity = cameraRotation * referenceLocalGravity;
        if (!currentGravity.allFinite() || currentGravity.norm() <= 1e-6f) {
            continue;
        }
        currentGravity.normalize();
        const float angleBefore = std::acos(std::max(-1.0f, std::min(
            1.0f, currentGravity.dot(gravity))));

        Eigen::Matrix3f tiltCorrection = Eigen::Matrix3f::Identity();
        if (config.stabilize_tilt && angleBefore > 1e-7f &&
            maximumTiltRadians > 0.0f) {
            Eigen::Quaternionf full = Eigen::Quaternionf::FromTwoVectors(
                currentGravity, gravity);
            if (full.coeffs().allFinite() && full.norm() > 1e-6f) {
                full.normalize();
                const float fraction = std::min(
                    1.0f, maximumTiltRadians / angleBefore);
                tiltCorrection = Eigen::Quaternionf::Identity()
                    .slerp(fraction, full).normalized().toRotationMatrix();
            }
        }

        const float heightDelta = std::max(
            -config.maximum_height_correction_m,
            std::min(config.maximum_height_correction_m,
                     referenceHeight - cameraPosition.z()));
        Eigen::Vector3f correctedPosition = cameraPosition;
        correctedPosition.z() += heightDelta;

        Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
        correction.block<3, 3>(0, 0) = tiltCorrection;
        correction.block<3, 1>(0, 3) =
            correctedPosition - tiltCorrection * cameraPosition;
        if (!correction.allFinite()) continue;
        corrections[index] = correction;

        Eigen::Vector3f correctedGravity =
            tiltCorrection * currentGravity;
        correctedGravity.normalize();
        const float angleAfter = std::acos(std::max(-1.0f, std::min(
            1.0f, correctedGravity.dot(gravity))));
        correctedHeights.push_back(correctedPosition.z());
        tiltBefore.push_back(angleBefore * 57.2957795131f);
        tiltAfter.push_back(angleAfter * 57.2957795131f);
        localReport.maximum_height_correction_m = std::max(
            localReport.maximum_height_correction_m,
            std::abs(heightDelta));
        localReport.maximum_tilt_correction_deg = std::max(
            localReport.maximum_tilt_correction_deg,
            RotationDegrees(tiltCorrection));
        if (std::abs(heightDelta) > 1e-5f ||
            RotationDegrees(tiltCorrection) > 1e-4f) {
            ++localReport.keyframes_corrected;
        }
    }

    localReport.applied = localReport.keyframes_corrected > 0;
    localReport.reference_height_m = referenceHeight;
    localReport.height_span_before_m =
        Quantile(heights, 0.95f) - Quantile(heights, 0.05f);
    localReport.height_span_after_m = correctedHeights.empty() ?
        localReport.height_span_before_m :
        Quantile(correctedHeights, 0.95f) -
        Quantile(correctedHeights, 0.05f);
    localReport.tilt_p90_before_deg = Quantile(tiltBefore, 0.90f);
    localReport.tilt_p90_after_deg = Quantile(tiltAfter, 0.90f);
    if (report) *report = localReport;
    return corrections;
}

RgbdKeyframeCorrectionVector RgbdDenseMapper::BuildPlanarPoseCorrections(
    Map* map,
    const Eigen::Matrix4f& T_client_to_global,
    const RgbdPlanarPoseConfig& config,
    RgbdPlanarPoseReport* report) {
    RgbdPlanarPoseReport localReport;
    if (report) *report = localReport;
    if (!map || !T_client_to_global.allFinite() || !config.enabled) return {};
    int recoverySkipped = 0;
    const std::vector<KeyFrame*> keyframes = SortedKeyframes(
        map, config.include_recovery_keyframes, &recoverySkipped);
    RgbdPoseMatrixVector poses;
    poses.reserve(keyframes.size());
    for (KeyFrame* keyframe : keyframes) {
        poses.push_back(T_client_to_global *
                        keyframe->GetPoseInverse().matrix());
    }
    const RgbdPoseMatrixVector matrices = EstimatePlanarPoseCorrections(
        poses, config, &localReport);
    localReport.keyframes_total += recoverySkipped;
    if (report) *report = localReport;
    if (!localReport.applied || matrices.size() != keyframes.size()) return {};

    RgbdKeyframeCorrectionVector output;
    output.reserve(keyframes.size());
    for (size_t index = 0; index < keyframes.size(); ++index) {
        if (!matrices[index].allFinite()) continue;
        RgbdKeyframeCorrection item;
        item.keyframe = keyframes[index];
        item.correction = matrices[index];
        item.support_windows = 1;
        output.push_back(std::move(item));
    }
    return output;
}

RgbdSurfaceFrameVector RgbdDenseMapper::SampleSurfaceFrames(
    Map* map,
    const std::string& depthSource,
    double sourceFps,
    const Eigen::Matrix4f& T_client_to_global,
    int pixelStep,
    int maxSamplesPerKeyframe,
    const RgbdKeyframeCorrectionVector* poseCorrections) const {
    RgbdSurfaceFrameVector result;
    if (!map || !ValidConfig(mConfig) ||
        !T_client_to_global.allFinite() || pixelStep <= 0 ||
        maxSamplesPerKeyframe <= 0) {
        return result;
    }

    FrameInput depthInput(depthSource, sourceFps, cv::IMREAD_UNCHANGED);
    if (!depthInput.Open()) return result;
    const std::vector<KeyFrame*> keyframes = SortedKeyframes(
        map, mConfig.include_recovery_keyframes);
    if (keyframes.empty()) return result;
    const cv::Mat cameraRays = BuildCameraRayLookup(
        *keyframes.front(), depthInput.ImageSize(), mConfig, pixelStep);
    if (cameraRays.empty()) return result;

    std::unordered_map<const KeyFrame*, const RgbdKeyframeCorrection*>
        correctionByKeyframe;
    if (poseCorrections) {
        correctionByKeyframe.reserve(poseCorrections->size());
        for (const RgbdKeyframeCorrection& item : *poseCorrections) {
            if (item.keyframe && item.support_windows > 0 &&
                item.correction.allFinite()) {
                correctionByKeyframe[item.keyframe] = &item;
            }
        }
    }

    result.reserve(keyframes.size());
    for (KeyFrame* keyframe : keyframes) {
        const int sourceIndex = SourceFrameIndex(
            keyframe->mTimeStamp, sourceFps, mConfig);
        InputFrame depthFrame;
        if (sourceIndex < 0 || !depthInput.ReadAt(sourceIndex, depthFrame)) {
            continue;
        }
        const cv::Mat& depth = depthFrame.image;
        if (depth.empty() || depth.channels() != 1 ||
            (depth.type() != CV_8UC1 && depth.type() != CV_16UC1 &&
             depth.type() != CV_32FC1) ||
            depth.size() != cameraRays.size()) {
            continue;
        }

        RgbdSurfaceFrame frame;
        frame.keyframe = keyframe;
        frame.T_camera_to_global =
            T_client_to_global * keyframe->GetPoseInverse().matrix();
        const auto correctionIt = correctionByKeyframe.find(keyframe);
        if (correctionIt != correctionByKeyframe.end()) {
            frame.T_camera_to_global = ApplyPoseCorrection(
                frame.T_camera_to_global,
                correctionIt->second->correction);
        }
        if (!frame.T_camera_to_global.allFinite()) continue;
        frame.camera_position = Apply(
            frame.T_camera_to_global, Eigen::Vector3f::Zero());
        frame.points.reserve(static_cast<size_t>(maxSamplesPerKeyframe));
        frame.weights.reserve(static_cast<size_t>(maxSamplesPerKeyframe));
        for (int y = 1; y + 1 < depth.rows; y += pixelStep) {
            for (int x = 1; x + 1 < depth.cols; x += pixelStep) {
                if (static_cast<int>(frame.points.size()) >=
                    maxSamplesPerKeyframe) {
                    break;
                }
                const float z = DepthMeters(
                    depth, y, x, mConfig.depth_map_factor);
                if (z < mConfig.min_depth_m || z > mConfig.max_depth_m ||
                    IsDepthEdge(depth, y, x, z, mConfig)) {
                    continue;
                }
                const cv::Vec2f ray = cameraRays.at<cv::Vec2f>(y, x);
                if (!std::isfinite(ray[0]) || !std::isfinite(ray[1])) continue;
                const Eigen::Vector3f point = Apply(
                    frame.T_camera_to_global,
                    Eigen::Vector3f(ray[0] * z, ray[1] * z, z));
                float incidence = 1.0f;
                if (!IncidenceWeight(
                        depth, cameraRays, y, x, mConfig, incidence)) {
                    continue;
                }
                if (point.allFinite()) {
                    frame.points.push_back(point);
                    frame.weights.push_back(incidence);
                }
            }
            if (static_cast<int>(frame.points.size()) >=
                maxSamplesPerKeyframe) {
                break;
            }
        }
        if (!frame.points.empty()) result.push_back(std::move(frame));
    }
    return result;
}

RgbdDenseMapper::Result RgbdDenseMapper::Build(
    Map* map,
    const std::string& depthSource,
    double sourceFps,
    const Eigen::Matrix4f& T_client_to_global,
    const RgbdKeyframeCorrectionVector* poseCorrections,
    const BeliefMap* priorMap) const {
    Result result;
    if (!map || !ValidConfig(mConfig) || !T_client_to_global.allFinite()) {
        std::cerr << "[RgbdDenseMapper] 参数或地图无效" << std::endl;
        return result;
    }

    FrameInput depthInput(depthSource, sourceFps, cv::IMREAD_UNCHANGED);
    if (!depthInput.Open()) return result;

    int recoverySkipped = 0;
    const std::vector<KeyFrame*> keyframes = SortedKeyframes(
        map, mConfig.include_recovery_keyframes, &recoverySkipped);
    result.report.keyframes_total = keyframes.size() +
                                    static_cast<size_t>(recoverySkipped);
    result.report.recovery_keyframes_skipped =
        static_cast<size_t>(recoverySkipped);

    std::unordered_map<const KeyFrame*, const RgbdKeyframeCorrection*>
        correctionByKeyframe;
    if (poseCorrections) {
        correctionByKeyframe.reserve(poseCorrections->size());
        for (const RgbdKeyframeCorrection& item : *poseCorrections) {
            if (item.keyframe && item.support_windows > 0 &&
                item.correction.allFinite()) {
                correctionByKeyframe[item.keyframe] = &item;
            }
        }
    }

    const cv::Mat cameraRays = keyframes.empty()
        ? cv::Mat()
        : BuildCameraRayLookup(*keyframes.front(), depthInput.ImageSize(), mConfig);
    if (cameraRays.empty()) {
        std::cerr << "[RgbdDenseMapper] 无法构造深度像素射线" << std::endl;
        return result;
    }

    std::unordered_map<VoxelKey, OccupiedAccumulator, VoxelKeyHash> occupied;
    std::unordered_map<VoxelKey, FreeAccumulator, VoxelKeyHash> free;
    PriorProbeViewVector priorProbeViews;
    if (priorMap && mConfig.enable_prior_depth_probe) {
        priorProbeViews.reserve(keyframes.size());
    }

    for (size_t viewIndex = 0; viewIndex < keyframes.size(); ++viewIndex) {
        KeyFrame* keyframe = keyframes[viewIndex];
        const int sourceIndex = SourceFrameIndex(
            keyframe->mTimeStamp, sourceFps, mConfig);
        InputFrame depthFrame;
        if (sourceIndex < 0 || !depthInput.ReadAt(sourceIndex, depthFrame)) {
            ++result.report.keyframes_missing_depth;
            continue;
        }
        const cv::Mat& depth = depthFrame.image;
        if (depth.empty() || depth.channels() != 1 ||
            (depth.type() != CV_8UC1 && depth.type() != CV_16UC1 &&
             depth.type() != CV_32FC1)) {
            ++result.report.keyframes_missing_depth;
            continue;
        }

        if (depth.size() != cameraRays.size()) {
            ++result.report.keyframes_missing_depth;
            continue;
        }
        Eigen::Matrix4f T_camera_to_global =
            T_client_to_global * keyframe->GetPoseInverse().matrix();
        const auto correctionIt = correctionByKeyframe.find(keyframe);
        if (correctionIt != correctionByKeyframe.end()) {
            T_camera_to_global = ApplyPoseCorrection(
                T_camera_to_global, correctionIt->second->correction);
        }
        if (!T_camera_to_global.allFinite()) continue;
        const Eigen::Vector3f camera = Apply(
            T_camera_to_global, Eigen::Vector3f::Zero());

        if (priorMap && mConfig.enable_prior_depth_probe) {
            PriorProbeView probe;
            probe.keyframe = keyframe;
            // FrameInput may reuse decoder buffers for video input, so each
            // keyframe must retain its own immutable depth image for probing.
            probe.depth = depth.clone();
            probe.T_global_to_camera = T_camera_to_global.inverse();
            probe.camera_position = camera;
            const int trackingWidth = mConfig.tracking_image_width > 0
                ? mConfig.tracking_image_width : depth.cols;
            const int trackingHeight = mConfig.tracking_image_height > 0
                ? mConfig.tracking_image_height : depth.rows;
            probe.scale_x = static_cast<float>(depth.cols) /
                            static_cast<float>(trackingWidth);
            probe.scale_y = static_cast<float>(depth.rows) /
                            static_cast<float>(trackingHeight);
            if (probe.T_global_to_camera.allFinite() &&
                probe.camera_position.allFinite()) {
                priorProbeViews.push_back(std::move(probe));
            }
        }

        int samples = 0;
        for (int y = 1; y + 1 < depth.rows; y += mConfig.surface_pixel_step) {
            for (int x = 1; x + 1 < depth.cols; x += mConfig.surface_pixel_step) {
                if (samples >= mConfig.max_surface_samples_per_keyframe) break;
                const float z = DepthMeters(depth, y, x, mConfig.depth_map_factor);
                if (z < mConfig.min_depth_m || z > mConfig.max_depth_m) continue;
                if (IsDepthEdge(depth, y, x, z, mConfig)) {
                    ++result.report.depth_samples_rejected_edge;
                    continue;
                }
                const cv::Vec2f ray = cameraRays.at<cv::Vec2f>(y, x);
                if (!std::isfinite(ray[0]) || !std::isfinite(ray[1])) continue;
                const Eigen::Vector3f cameraPoint(ray[0] * z, ray[1] * z, z);
                float incidence = 1.0f;
                if (!IncidenceWeight(
                        depth, cameraRays, y, x, mConfig, incidence)) {
                    ++result.report.depth_samples_rejected_incidence;
                    continue;
                }
                const Eigen::Vector3f global = Apply(
                    T_camera_to_global, cameraPoint);
                if (!global.allFinite()) continue;
                auto& accumulator = occupied[
                    MapUpdater::PointToVoxel(global, mConfig.voxel_size)];
                accumulator.sum += incidence * global;
                accumulator.weight_sum += incidence;
                ++accumulator.count;
                // A voxel may receive many samples from one image. Count the
                // keyframe only once so promotion can require independent
                // temporal support rather than raw pixel density.
                if (accumulator.last_view != static_cast<int>(viewIndex)) {
                    accumulator.last_view = static_cast<int>(viewIndex);
                    ++accumulator.views;
                }
                ++samples;
                ++result.report.depth_samples_valid;
            }
            if (samples >= mConfig.max_surface_samples_per_keyframe) break;
        }

        if (mConfig.generate_free_space) {
            for (int y = 1; y + 1 < depth.rows; y += mConfig.free_pixel_step) {
                for (int x = 1; x + 1 < depth.cols; x += mConfig.free_pixel_step) {
                    const float z = DepthMeters(depth, y, x, mConfig.depth_map_factor);
                    if (z < mConfig.min_depth_m || z > mConfig.max_depth_m) continue;
                    if (IsDepthEdge(depth, y, x, z, mConfig)) continue;
                    const cv::Vec2f ray = cameraRays.at<cv::Vec2f>(y, x);
                    if (!std::isfinite(ray[0]) || !std::isfinite(ray[1])) continue;
                    const Eigen::Vector3f cameraPoint(ray[0] * z, ray[1] * z, z);
                    float incidence = 1.0f;
                    if (!IncidenceWeight(
                            depth, cameraRays, y, x, mConfig, incidence)) {
                        continue;
                    }
                    const Eigen::Vector3f surface = Apply(
                        T_camera_to_global, cameraPoint);
                    const Eigen::Vector3f direction = surface - camera;
                    for (const VoxelKey& key : TraceFreeVoxels(
                             camera, surface, mConfig.voxel_size,
                             mConfig.free_surface_margin_m)) {
                        auto& accumulator = free[key];
                        if (accumulator.last_view != static_cast<int>(viewIndex)) {
                            accumulator.last_view = static_cast<int>(viewIndex);
                            ++accumulator.views;
                            accumulator.direction_sum += direction;
                            accumulator.source_mask |= EvidenceSensorDepth;
                        }
                    }
                }
            }
        }
        ++result.report.keyframes_used;
    }

    if (priorMap && mConfig.enable_prior_depth_probe &&
        !priorProbeViews.empty()) {
        const auto priorVoxels = priorMap->CommittedGeometry();
        result.report.prior_voxels_tested = priorVoxels.size();
        std::cout << "[RGB-D prior depth probe] committed="
                  << priorVoxels.size() << " views=" << priorProbeViews.size()
                  << " nearest=" << mConfig.prior_probe_nearest_views
                  << " max_valid=" << mConfig.prior_probe_max_valid_views
                  << " margin=" << mConfig.prior_probe_free_margin_m
                  << " m + " << mConfig.prior_probe_relative_margin
                  << "*depth" << std::endl;

        pcl::PointCloud<pcl::PointXYZ>::Ptr cameraCloud(
            new pcl::PointCloud<pcl::PointXYZ>());
        cameraCloud->reserve(priorProbeViews.size());
        for (const PriorProbeView& view : priorProbeViews) {
            cameraCloud->push_back(pcl::PointXYZ(
                view.camera_position.x(), view.camera_position.y(),
                view.camera_position.z()));
        }
        pcl::KdTreeFLANN<pcl::PointXYZ> cameraTree;
        cameraTree.setInputCloud(cameraCloud);
        const int nearestCount = std::min(
            static_cast<int>(priorProbeViews.size()),
            std::max(1, mConfig.prior_probe_nearest_views));
        const int maximumValidViews = std::max(
            1, mConfig.prior_probe_max_valid_views);
        std::vector<int> nearestIndices(static_cast<size_t>(nearestCount));
        std::vector<float> nearestSquaredDistances(
            static_cast<size_t>(nearestCount));
        const float maximumDistanceSquared =
            mConfig.max_depth_m * mConfig.max_depth_m;
        const int border = std::max(
            1, mConfig.prior_probe_patch_radius_px + 1);

        size_t processed = 0;
        for (const BeliefMap::CommittedGeometryVoxel& voxel : priorVoxels) {
            ++processed;
            pcl::PointXYZ query(
                voxel.centroid.x(), voxel.centroid.y(), voxel.centroid.z());
            const int found = cameraTree.nearestKSearch(
                query, nearestCount, nearestIndices,
                nearestSquaredDistances);
            int validViews = 0;
            int freeViews = 0;
            int occupiedViews = 0;
            for (int neighbor = 0; neighbor < found; ++neighbor) {
                if (nearestSquaredDistances[static_cast<size_t>(neighbor)] >
                    maximumDistanceSquared) {
                    continue;
                }
                const PriorProbeView& view = priorProbeViews[
                    static_cast<size_t>(
                        nearestIndices[static_cast<size_t>(neighbor)])];
                float pixelX = 0.0f;
                float pixelY = 0.0f;
                float expectedDepth = 0.0f;
                if (!ProjectPriorVoxel(
                        view, voxel.centroid, border,
                        pixelX, pixelY, expectedDepth) ||
                    expectedDepth < mConfig.min_depth_m ||
                    expectedDepth > mConfig.max_depth_m) {
                    continue;
                }
                float measuredDepth = 0.0f;
                if (!RobustPatchDepth(
                        view.depth, pixelX, pixelY,
                        mConfig, measuredDepth)) {
                    continue;
                }
                ++validViews;
                const float freeMargin = std::max(
                    mConfig.prior_probe_free_margin_m,
                    mConfig.prior_probe_relative_margin * expectedDepth);
                const float occupiedMargin = std::max(
                    1.25f * mConfig.voxel_size,
                    0.5f * freeMargin);
                if (measuredDepth > expectedDepth + freeMargin) {
                    ++freeViews;
                } else if (std::abs(measuredDepth - expectedDepth) <=
                           occupiedMargin) {
                    ++occupiedViews;
                }
                if (validViews >= maximumValidViews) break;
            }

            if (validViews <= 0) continue;
            ++result.report.prior_voxels_visible;
            if (freeViews > 0) {
                auto& accumulator = free[voxel.key];
                accumulator.projected_free_views = std::max(
                    accumulator.projected_free_views, freeViews);
                accumulator.projected_occupied_views = std::max(
                    accumulator.projected_occupied_views, occupiedViews);
                accumulator.source_mask |= EvidenceProjectedDepth;
            }
            if (freeViews > occupiedViews) {
                ++result.report.prior_voxels_free;
            } else if (occupiedViews > 0 && occupiedViews >= freeViews) {
                ++result.report.prior_voxels_confirmed;
            } else {
                ++result.report.prior_voxels_ambiguous;
            }
            if (processed % 500000u == 0u) {
                std::cout << "[RGB-D prior depth probe] processed="
                          << processed << "/" << priorVoxels.size()
                          << std::endl;
            }
        }
    }

    result.hits.reserve(occupied.size());
    for (const auto& item : occupied) {
        ObservationDelta::Hit hit;
        hit.key = item.first;
        hit.n_points = std::max(
            1, static_cast<int>(std::lround(item.second.weight_sum)));
        hit.n_views = std::max(1, item.second.views);
        const float denominator = std::max(
            1e-6f, item.second.weight_sum);
        hit.centroid = item.second.sum / denominator;
        hit.source_mask = EvidenceSensorDepth;
        result.hits.push_back(std::move(hit));
    }

    result.free_space.reserve(free.size());
    for (const auto& item : free) {
        if (occupied.find(item.first) != occupied.end()) continue;
        ObservationDelta::FreeSpace evidence;
        evidence.key = item.first;
        evidence.n_views = std::max(
            item.second.views, item.second.projected_free_views);
        evidence.projected_free_views =
            item.second.projected_free_views;
        evidence.projected_occupied_views =
            item.second.projected_occupied_views;
        evidence.view_dir = item.second.direction_sum;
        evidence.source_mask = item.second.source_mask != 0
            ? item.second.source_mask : EvidenceSensorDepth;
        result.free_space.push_back(std::move(evidence));
    }
    result.report.occupied_voxels = result.hits.size();
    result.report.free_voxels = result.free_space.size();

    std::cout << "[RgbdDenseMapper] keyframes=" << result.report.keyframes_used
              << "/" << result.report.keyframes_total
              << " missing_depth=" << result.report.keyframes_missing_depth
              << " samples=" << result.report.depth_samples_valid
              << " edge_rejected=" << result.report.depth_samples_rejected_edge
              << " incidence_rejected="
              << result.report.depth_samples_rejected_incidence
              << " occupied_voxels=" << result.report.occupied_voxels
              << " free_voxels=" << result.report.free_voxels;
    if (result.report.prior_voxels_tested > 0) {
        std::cout << " prior_probe(tested/visible/free/confirmed/ambiguous)="
                  << result.report.prior_voxels_tested << "/"
                  << result.report.prior_voxels_visible << "/"
                  << result.report.prior_voxels_free << "/"
                  << result.report.prior_voxels_confirmed << "/"
                  << result.report.prior_voxels_ambiguous;
    }
    std::cout << std::endl;
    return result;
}

void RgbdDenseMapper::MergeIntoDelta(const Result& dense,
                                     ObservationDelta& delta) {
    std::unordered_map<VoxelKey, cv::Mat, VoxelKeyHash> descriptors;
    descriptors.reserve(delta.hits.size());
    for (const auto& sparse : delta.hits) {
        if (!sparse.descriptor.empty()) descriptors[sparse.key] = sparse.descriptor;
    }

    delta.hits = dense.hits;
    for (auto& hit : delta.hits) {
        const auto found = descriptors.find(hit.key);
        if (found != descriptors.end()) hit.descriptor = found->second.clone();
    }
    delta.free_space = dense.free_space;
}

} // namespace ORB_SLAM3
